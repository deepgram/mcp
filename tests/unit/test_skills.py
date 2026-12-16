"""Tests for serving the bundled skills over the MCP Skills extension.

The requirements quoted in the test names and comments come from the
extension's specification:
https://github.com/modelcontextprotocol/ext-skills/blob/main/specification/beta/skills.mdx

Most tests here run a real MCP client against the real proxy (see harness.py)
and check what arrives over the wire. They need no API key and no network.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator
from mcp.shared.exceptions import MCPError

import deepgram_mcp
from deepgram_mcp.skills import (
    CACHE_TTL_MS,
    EXTENSION_ID,
    MAX_BYTES_PER_SKILL,
    MAX_FILES_PER_SKILL,
    SkillCatalog,
)

from .harness import FakeRemote, proxy_in_memory, proxy_over_sse, request

ERAS = ["legacy", "modern"]
INVALID_PARAMS = -32602
METHOD_NOT_FOUND = -32601

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = Path(deepgram_mcp.__file__).parent / "bundled_skills"
SCHEMA = json.loads(
    (Path(__file__).parent / "fixtures" / "ext-skills" / "schema.json").read_text(
        encoding="utf-8"
    )
)

# A skill with supporting files, used where a test needs one specific skill.
API_SKILL = "skill://api/SKILL.md"
API_REFERENCE = "skill://api/references/listen.md"


def bundled_files() -> dict[str, bytes]:
    """Every skill file in the package, read from disk, keyed by its URI.

    This walks the directory on its own, without the code under test, so the
    tests can compare what the server serves with what is really shipped.
    """
    return {
        "skill://" + path.relative_to(BUNDLE_DIR).as_posix(): path.read_bytes()
        for path in sorted(BUNDLE_DIR.rglob("*"))
        if path.is_file() and path.parent != BUNDLE_DIR
    }


def skill_uris() -> list[str]:
    return sorted(
        uri for uri in bundled_files() if re.fullmatch(r"skill://[^/]+/SKILL\.md", uri)
    )


def assert_matches_schema(definition: str, result: dict[str, Any]) -> None:
    """Validate a result against a definition of the extension's JSON schema."""
    validator = Draft202012Validator(
        {"$ref": f"#/$defs/{definition}", "$defs": SCHEMA["$defs"]}
    )
    errors = sorted(validator.iter_errors(result), key=lambda error: list(error.path))
    assert not errors, [f"{list(e.path)}: {e.message}" for e in errors]


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def content_bytes(read_result: dict[str, Any]) -> bytes:
    """The raw bytes of the single content item of a resources/read result."""
    (content,) = read_result["contents"]
    if "text" in content:
        return content["text"].encode("utf-8")
    return base64.b64decode(content["blob"])


def as_bytes(contents: dict[str, Any]) -> dict[str, bytes]:
    """File contents as bytes, with text encoded as UTF-8."""
    return {
        path: content.encode("utf-8") if isinstance(content, str) else content
        for path, content in contents.items()
    }


def catalog_of(contents: dict[str, Any]) -> SkillCatalog:
    """A catalog of the skills made up of these files, keyed ``<skill>/<path>``."""
    return SkillCatalog.from_files(as_bytes(contents))


def write_files(root: Path, files: dict[str, bytes]) -> None:
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def load_sync_script() -> ModuleType:
    """Import scripts/sync_skills.py, which is not part of the package."""
    spec = importlib.util.spec_from_file_location(
        "sync_skills", REPO_ROOT / "scripts" / "sync_skills.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sync_skills = load_sync_script()


@pytest.fixture
def remote() -> FakeRemote:
    return FakeRemote()


class TestBundle:
    """The skills in the package are the pinned revision of deepgram/skills."""

    def test_ships_skills(self) -> None:
        assert len(skill_uris()) >= 1

    def test_source_record_names_the_pinned_revision(self) -> None:
        source = json.loads((BUNDLE_DIR / "SOURCE.json").read_text())
        assert source["repository"] == "https://github.com/deepgram/skills"
        assert source["revision"] == sync_skills.pinned_revision()

    def test_files_are_unchanged_since_they_were_synced(self) -> None:
        """Fails if a bundled file was edited, added or removed by hand."""
        source = json.loads((BUNDLE_DIR / "SOURCE.json").read_text())
        recorded = {f"skill://{path}": d for path, d in source["files"].items()}
        assert {uri: digest(data) for uri, data in bundled_files().items()} == recorded

    def test_catalog_serves_exactly_the_bundled_files(self) -> None:
        catalog = SkillCatalog.bundled()
        served = {file.uri: file.data for file in catalog.files}
        assert served == bundled_files()
        assert sorted(skill.uri for skill in catalog.skills) == skill_uris()

    def test_catalog_serves_the_files_the_sync_script_recorded(self) -> None:
        source = json.loads((BUNDLE_DIR / "SOURCE.json").read_text())
        served = [file.uri for file in SkillCatalog.bundled().files]
        assert sorted(served) == sorted(f"skill://{path}" for path in source["files"])

    def test_skill_names_follow_the_agent_skills_naming_rules(self) -> None:
        """1-64 characters, lowercase letters, digits and single hyphens."""
        names = [skill.frontmatter["name"] for skill in SkillCatalog.bundled().skills]
        for name in names:
            assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name), name
            assert len(name) <= 64
        assert len(names) == len(set(names))

    def test_skills_are_within_the_limits_every_host_accepts(self) -> None:
        for skill in SkillCatalog.bundled().skills:
            assert len(skill.files) <= MAX_FILES_PER_SKILL
            assert sum(file.size for file in skill.files) <= MAX_BYTES_PER_SKILL


class TestCatalogLoading:
    """The rules for a skill, exercised on small skills given as file contents."""

    def test_loads_a_skill_with_supporting_files(self) -> None:
        (skill,) = catalog_of(
            {
                "refunds/SKILL.md": "---\nname: refunds\ndescription: Refund people\n---\n# Refunds\n",
                "refunds/examples/email.md": "Dear customer\n",
                "refunds/scripts/run.py": "print('hi')\n",
            }
        ).skills
        assert skill.uri == "skill://refunds/SKILL.md"
        assert [file.uri for file in skill.files] == [
            "skill://refunds/SKILL.md",
            "skill://refunds/examples/email.md",
            "skill://refunds/scripts/run.py",
        ]
        assert skill.files[0].mime_type == "text/markdown"

    def test_frontmatter_passes_through_unchanged(self) -> None:
        (skill,) = catalog_of(
            {
                "refunds/SKILL.md": (
                    "---\n"
                    "name: refunds\n"
                    "description: >\n"
                    "  Refund people\n"
                    "  politely.\n"
                    "license: Apache-2.0\n"
                    "allowed-tools: Bash(git:*) Read\n"
                    "metadata:\n"
                    "  author: example\n"
                    "  tags: [a, b]\n"
                    "---\n"
                    "Body\n"
                )
            }
        ).skills
        assert skill.frontmatter == {
            "name": "refunds",
            "description": "Refund people politely.\n",
            "license": "Apache-2.0",
            "allowed-tools": "Bash(git:*) Read",
            "metadata": {"author": "example", "tags": ["a", "b"]},
        }

    def test_folded_description_on_the_last_line_keeps_its_newline(self) -> None:
        """Every bundled skill ends its frontmatter this way.

        The MCP conformance suite, and any host that parses with a YAML 1.2
        library, reads this description with a trailing newline. An entry
        without it fails the host's frontmatter comparison, and the host then
        refuses to load the skill.
        """
        (skill,) = catalog_of(
            {"a/SKILL.md": "---\nname: a\ndescription: >\n  One\n  two.\n---\nBody\n"}
        ).skills
        assert skill.frontmatter == {"name": "a", "description": "One two.\n"}

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            # Strings under YAML 1.2. PyYAML alone, which follows YAML 1.1, reads
            # these as booleans, a base-60 number and a date.
            ("yes", "yes"),
            ("NO", "NO"),
            ("on", "on"),
            ("off", "off"),
            ("12:30:00", "12:30:00"),
            ("2026-01-01", "2026-01-01"),
            ("1_000", "1_000"),
            ("0b101", "0b101"),
            ("1.8.0", "1.8.0"),
            # Numbers, booleans and null under YAML 1.2.
            ("0755", 755),
            ("08", 8),
            ("0o755", 493),
            ("0x1F", 31),
            ("-12", -12),
            ("1e3", 1000.0),
            ("1.10", 1.1),
            (".5", 0.5),
            ("true", True),
            ("FALSE", False),
            ("tRUE", "tRUE"),
            ("~", None),
            ("Null", None),
            ("[a, 1, yes, true]", ["a", 1, "yes", True]),
            ("{a: 1, b: no}", {"a": 1, "b": "no"}),
        ],
    )
    def test_frontmatter_values_are_read_as_yaml_1_2(
        self, value: str, expected: object
    ) -> None:
        """A host compares its own parse with the entry and refuses a mismatch.

        The expected values are what the JavaScript ``yaml`` library, which the
        MCP conformance suite uses, gives for the same text.
        """
        (skill,) = catalog_of(
            {"a/SKILL.md": f"---\nname: a\ndescription: b\nextra: {value}\n---\n"}
        ).skills
        assert skill.frontmatter["extra"] == expected
        assert type(skill.frontmatter["extra"]) is type(expected)

    def test_a_boolean_looking_key_stays_a_string(self) -> None:
        (skill,) = catalog_of(
            {"a/SKILL.md": "---\nname: a\ndescription: b\non: push\n---\n"}
        ).skills
        assert skill.frontmatter == {"name": "a", "description": "b", "on": "push"}

    def test_digest_and_size_cover_the_raw_bytes(self) -> None:
        body = "---\nname: a\ndescription: b\n---\nCafé ☕\r\n"
        (skill,) = catalog_of({"a/SKILL.md": body}).skills
        raw = body.encode("utf-8")
        assert skill.entry()["resources"] == [
            {"uri": "skill://a/SKILL.md", "digest": digest(raw), "size": len(raw)}
        ]

    def test_a_file_that_is_not_utf8_has_no_text(self) -> None:
        (skill,) = catalog_of(
            {
                "a/SKILL.md": "---\nname: a\ndescription: b\n---\n",
                "a/assets/logo.png": b"\x89PNG\r\n\x1a\n\xff\xfe",
            }
        ).skills
        logo = skill.files[1]
        assert logo.text is None
        assert logo.mime_type == "image/png"
        assert logo.size == 10

    def test_file_names_are_percent_encoded_in_uris(self) -> None:
        (skill,) = catalog_of(
            {
                "a/SKILL.md": "---\nname: a\ndescription: b\n---\n",
                "a/my notes.md": "x",
            }
        ).skills
        assert skill.files[1].uri == "skill://a/my%20notes.md"

    @pytest.mark.parametrize(
        ("files", "message"),
        [
            ({"a/notes.md": "x"}, "no SKILL.md"),
            ({"notes.md": "x"}, "not in a skill directory"),
            ({"a/SKILL.md": "# No frontmatter\n"}, "does not start with frontmatter"),
            ({"a/SKILL.md": "---\n- one\n---\n"}, "not a mapping"),
            ({"a/SKILL.md": "---\nname: a\n---\n"}, "no string 'description'"),
            ({"a/SKILL.md": "---\ndescription: b\n---\n"}, "no string 'name'"),
            (
                {"a/SKILL.md": "---\nname: other\ndescription: b\n---\n"},
                "does not match the name in its frontmatter",
            ),
            (
                {"a/SKILL.md": "---\nname: a\ndescription: b\nname: a\n---\n"},
                "key 'name' is duplicated",
            ),
            (
                {"a/SKILL.md": "---\nname: a\ndescription: b\n1: x\n---\n"},
                "key 1 is not a string",
            ),
            (
                {"a/SKILL.md": "---\nname: a\ndescription: b\nmax: .inf\n---\n"},
                "not JSON",
            ),
            (
                {"a/SKILL.md": "---\nname: a\ndescription: [b\n---\n"},
                "frontmatter is not valid",
            ),
        ],
    )
    def test_rejects_a_skill_that_breaks_the_specification(
        self, files: dict[str, str], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            catalog_of(files)


class TestBundleDirectory:
    """Loading a bundle from disk: the directory the sync script writes."""

    SKILL_MD = "---\nname: a\ndescription: b\n---\n"

    def test_serves_only_the_files_the_bundle_records(self, tmp_path: Path) -> None:
        """Files that appear in an installed copy are not part of the skill."""
        recorded = {"a/SKILL.md": self.SKILL_MD, "a/scripts/run.py": "print('hi')\n"}
        write_files(
            tmp_path,
            as_bytes(
                {
                    **recorded,
                    "a/scripts/__pycache__/run.cpython-312.pyc": b"\x00compiled",
                    "a/.DS_Store": b"\x00",
                    "stray/notes.md": "not a skill",
                    "SOURCE.json": json.dumps({"files": dict.fromkeys(recorded, "")}),
                }
            ),
        )
        catalog = SkillCatalog.load(tmp_path)
        assert [file.uri for file in catalog.files] == [
            "skill://a/SKILL.md",
            "skill://a/scripts/run.py",
        ]

    @pytest.mark.parametrize("recorded", ["a/gone.md", "a", "b/SKILL.md"])
    def test_rejects_a_recorded_file_that_is_missing(
        self, tmp_path: Path, recorded: str
    ) -> None:
        source = {"files": {"a/SKILL.md": "", recorded: ""}}
        write_files(
            tmp_path,
            as_bytes({"a/SKILL.md": self.SKILL_MD, "SOURCE.json": json.dumps(source)}),
        )
        with pytest.raises(ValueError, match="is missing"):
            SkillCatalog.load(tmp_path)

    @pytest.mark.parametrize("source", ["{}", "[]", '{"files": []}'])
    def test_rejects_a_source_record_that_lists_no_files(
        self, tmp_path: Path, source: str
    ) -> None:
        write_files(tmp_path, as_bytes({"SOURCE.json": source}))
        with pytest.raises(ValueError, match="does not list the bundle's files"):
            SkillCatalog.load(tmp_path)


class TestSyncScript:
    """scripts/sync_skills.py, without the download."""

    REVISION = "0123456789abcdef0123456789abcdef01234567"
    FILES = as_bytes(
        {
            "a/SKILL.md": "---\nname: a\ndescription: b\n---\n",
            "a/references/more.md": "More\n",
            "b/SKILL.md": "---\nname: b\ndescription: c\n---\n",
        }
    )

    def test_the_catalog_loads_the_bundle_the_script_builds(
        self, tmp_path: Path
    ) -> None:
        write_files(tmp_path, sync_skills.build_bundle(self.REVISION, self.FILES))
        catalog = SkillCatalog.load(tmp_path)
        assert {file.uri: file.data for file in catalog.files} == {
            f"skill://{path}": data for path, data in self.FILES.items()
        }

    def test_the_bundle_records_the_revision_and_every_digest(self) -> None:
        bundle = sync_skills.build_bundle(self.REVISION, self.FILES)
        assert sorted(bundle) == ["SOURCE.json", *sorted(self.FILES)]
        assert json.loads(bundle["SOURCE.json"]) == {
            "repository": "https://github.com/deepgram/skills",
            "revision": self.REVISION,
            "files": {path: digest(data) for path, data in self.FILES.items()},
        }

    @pytest.mark.parametrize(
        ("files", "message"),
        [
            (
                {"a/SKILL.md": "---\nname: other\ndescription: b\n---\n"},
                "does not match",
            ),
            ({"a/SKILL.md": "---\nname: a\n---\n"}, "no string 'description'"),
            ({"c/notes.md": "x"}, "no SKILL.md"),
            ({"README.md": "x"}, "not in a skill directory"),
        ],
    )
    def test_refuses_skills_the_server_would_not_serve(
        self, files: dict[str, str], message: str
    ) -> None:
        """A bad pin stops at the sync, before it replaces a working bundle."""
        with pytest.raises(SystemExit, match=message):
            sync_skills.build_bundle(self.REVISION, {**self.FILES, **as_bytes(files)})

    def test_leaves_out_the_excluded_skills(self) -> None:
        excluded = sorted(sync_skills.EXCLUDED_SKILLS)
        assert excluded, "this test needs at least one excluded skill"
        files = {
            **self.FILES,
            **as_bytes({f"{name}/SKILL.md": "x" for name in excluded}),
            **as_bytes({f"{excluded[0]}/references/more.md": "x"}),
        }
        assert sync_skills.without_excluded(files) == self.FILES

    def test_refuses_an_excluded_skill_the_repository_does_not_have(self) -> None:
        """A renamed skill must not come back into the bundle unnoticed."""
        with pytest.raises(SystemExit, match="EXCLUDED_SKILLS"):
            sync_skills.without_excluded(self.FILES)

    def test_the_bundled_copy_has_no_excluded_skill(self) -> None:
        bundled = {path.split("/", 1)[0] for path in sync_skills.bundled_files()}
        assert bundled.isdisjoint(sync_skills.EXCLUDED_SKILLS)

    def test_the_bundled_copy_is_what_the_script_writes(self) -> None:
        """The whole directory, SOURCE.json included, byte for byte."""
        on_disk = sync_skills.bundled_files()
        skills = {path: d for path, d in on_disk.items() if path != "SOURCE.json"}
        revision = sync_skills.pinned_revision()
        assert sync_skills.build_bundle(revision, skills) == on_disk


@pytest.mark.parametrize("era", ERAS)
class TestSkillsExtension:
    async def test_declares_the_resources_capability(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            capabilities = session.server_capabilities
        assert capabilities is not None
        assert capabilities.resources is not None

    async def test_list_returns_an_entry_for_every_bundled_skill(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            result = await request(session, "skills/list")
        assert_matches_schema("ListSkillsResult", result)
        assert sorted(skill["uri"] for skill in result["skills"]) == skill_uris()
        assert "nextCursor" not in result

    async def test_list_carries_result_type_and_cache_hints(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            result = await request(session, "skills/list")
        assert result["resultType"] == "complete"
        assert result["ttlMs"] == CACHE_TTL_MS
        assert result["cacheScope"] == "public"

    async def test_skill_uri_ends_in_the_skill_name(
        self, remote: FakeRemote, era: str
    ) -> None:
        """The final segment of the skill path MUST equal frontmatter.name."""
        async with proxy_in_memory(remote, era=era) as session:
            skills = (await request(session, "skills/list"))["skills"]
        for skill in skills:
            assert skill["uri"] == f"skill://{skill['frontmatter']['name']}/SKILL.md"

    async def test_frontmatter_is_identical_to_the_served_skill_md(
        self, remote: FakeRemote, era: str
    ) -> None:
        """A host parses the SKILL.md it reads and compares it field by field."""
        async with proxy_in_memory(remote, era=era) as session:
            skills = (await request(session, "skills/list"))["skills"]
            for skill in skills:
                read = await request(session, "resources/read", uri=skill["uri"])
                text = content_bytes(read).decode("utf-8")
                assert text.startswith("---\n")
                block = text[4:].split("\n---\n", 1)[0] + "\n"
                frontmatter = yaml.safe_load(block)
                assert skill["frontmatter"] == frontmatter
                assert set(frontmatter) >= {"name", "description"}

    async def test_manifest_lists_every_file_of_the_skill_exactly_once(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            skills = (await request(session, "skills/list"))["skills"]
        on_disk = bundled_files()
        listed: list[str] = []
        for skill in skills:
            root = skill["uri"].removesuffix("SKILL.md")
            uris = [resource["uri"] for resource in skill["resources"]]
            assert skill["uri"] in uris
            assert len(uris) == len(set(uris))
            assert sorted(uris) == sorted(u for u in on_disk if u.startswith(root))
            listed += uris
        assert sorted(listed) == sorted(on_disk)

    async def test_digests_and_sizes_match_the_bytes_returned(
        self, remote: FakeRemote, era: str
    ) -> None:
        """Reads every file of every skill and verifies it as a host does."""
        on_disk = bundled_files()
        verified = 0
        async with proxy_in_memory(remote, era=era) as session:
            skills = (await request(session, "skills/list"))["skills"]
            for skill in skills:
                for resource in skill["resources"]:
                    read = await request(session, "resources/read", uri=resource["uri"])
                    data = content_bytes(read)
                    assert read["contents"][0]["uri"] == resource["uri"]
                    assert len(data) == resource["size"]
                    assert digest(data) == resource["digest"]
                    assert re.fullmatch(r"sha256:[0-9a-f]{64}", resource["digest"])
                    assert data == on_disk[resource["uri"]]
                    verified += 1
        assert verified == len(on_disk)

    async def test_get_returns_the_same_entry_as_list(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            listed = (await request(session, "skills/list"))["skills"]
            for entry in listed:
                result = await request(session, "skills/get", uri=entry["uri"])
                assert_matches_schema("GetSkillResult", result)
                assert result["skill"] == entry
                assert result["resultType"] == "complete"
                assert result["ttlMs"] == CACHE_TTL_MS
                assert result["cacheScope"] == "public"

    async def test_reads_a_skill_md_and_a_supporting_file(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            skill = (await request(session, "skills/get", uri=API_SKILL))["skill"]
            manifest = {r["uri"]: r for r in skill["resources"]}
            assert API_REFERENCE in manifest
            for uri in (API_SKILL, API_REFERENCE):
                read = await request(session, "resources/read", uri=uri)
                (content,) = read["contents"]
                assert content["uri"] == uri
                assert content["mimeType"] == "text/markdown"
                data = content["text"].encode("utf-8")
                assert len(data) == manifest[uri]["size"]
                assert digest(data) == manifest[uri]["digest"]

    async def test_get_rejects_an_unknown_skill(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            with pytest.raises(MCPError) as error:
                await request(session, "skills/get", uri="skill://nope/SKILL.md")
        assert error.value.code == INVALID_PARAMS
        assert "skill://nope/SKILL.md" in error.value.message

    async def test_get_rejects_a_uri_that_is_not_a_skill_md(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            with pytest.raises(MCPError) as error:
                await request(session, "skills/get", uri=API_REFERENCE)
        assert error.value.code == INVALID_PARAMS

    async def test_get_rejects_a_request_without_a_uri(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            with pytest.raises(MCPError) as error:
                await request(session, "skills/get")
        assert error.value.code == INVALID_PARAMS

    @pytest.mark.parametrize(
        "uri",
        [
            "skill://api/references/missing.md",
            "skill://nope/SKILL.md",
            "skill://api",
            "skill://SOURCE.json",
        ],
    )
    async def test_read_rejects_an_unknown_file(
        self, remote: FakeRemote, era: str, uri: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            with pytest.raises(MCPError) as error:
                await request(session, "resources/read", uri=uri)
        assert error.value.code == INVALID_PARAMS

    @pytest.mark.parametrize(
        "method", ["skills/list", "resources/list", "resources/templates/list"]
    )
    async def test_list_rejects_a_cursor_it_never_issued(
        self, remote: FakeRemote, era: str, method: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            with pytest.raises(MCPError) as error:
                await request(session, method, cursor="abc")
        assert error.value.code == INVALID_PARAMS

    async def test_skill_files_are_listed_as_resources(
        self, remote: FakeRemote, era: str
    ) -> None:
        """Clients without the extension see the files as ordinary resources."""
        async with proxy_in_memory(remote, era=era) as session:
            listed = (await session.list_resources()).resources
            skills = (await request(session, "skills/list"))["skills"]
        by_uri = {resource.uri: resource for resource in listed}
        assert sorted(by_uri) == sorted(bundled_files())
        for skill in skills:
            skill_md = by_uri[skill["uri"]]
            assert skill_md.name == skill["frontmatter"]["name"]
            assert skill_md.description == skill["frontmatter"]["description"]
            assert skill_md.mime_type == "text/markdown"

    async def test_there_are_no_resource_templates(
        self, remote: FakeRemote, era: str
    ) -> None:
        """A client that sees the resources capability may ask for templates."""
        async with proxy_in_memory(remote, era=era) as session:
            result = await request(session, "resources/templates/list")
        assert result["resourceTemplates"] == []

    async def test_tools_are_still_proxied(self, remote: FakeRemote, era: str) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            tools = (await session.list_tools()).tools
            result = await session.call_tool("search_docs", {"query": "nova-3"})
        assert [tool.name for tool in tools] == [tool.name for tool in remote.tools]
        assert remote.calls == [("search_docs", {"query": "nova-3"})]
        assert result.is_error is False

    async def test_tools_survive_skills_that_cannot_be_loaded(
        self, remote: FakeRemote, era: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def broken() -> SkillCatalog:
            raise ValueError("bundle is broken")

        async with proxy_in_memory(remote, era=era, load_skills=broken) as session:
            tools = (await session.list_tools()).tools
            with pytest.raises(MCPError) as error:
                await request(session, "skills/list")
        assert [tool.name for tool in tools] == [tool.name for tool in remote.tools]
        assert error.value.code == METHOD_NOT_FOUND
        assert "not serving skills: bundle is broken" in capsys.readouterr().err


class TestModernProtocol:
    """What only exists from protocol revision 2026-07-28, which the extension targets."""

    async def test_declares_the_skills_extension(self, remote: FakeRemote) -> None:
        async with proxy_in_memory(remote, era="modern") as session:
            capabilities = session.server_capabilities
        assert capabilities is not None
        assert capabilities.extensions == {EXTENSION_ID: {}}

    async def test_read_carries_result_type_and_cache_hints(
        self, remote: FakeRemote
    ) -> None:
        # The schema is that of revision 2026-07-28. On an older connection the
        # SDK leaves these three fields off resources/read, a method that
        # existed before them. skills/list and skills/get always carry them.
        async with proxy_in_memory(remote, era="modern") as session:
            read = await request(session, "resources/read", uri=API_SKILL)
        assert_matches_schema("ReadResourceResult", read)
        assert read["resultType"] == "complete"
        assert read["ttlMs"] == CACHE_TTL_MS
        assert read["cacheScope"] == "public"


@pytest.mark.parametrize("era", ERAS)
class TestSkillsOverSse:
    async def test_lists_and_reads_a_skill(self, remote: FakeRemote, era: str) -> None:
        async with proxy_over_sse(remote, era=era) as session:
            result = await request(session, "skills/list")
            skill = next(s for s in result["skills"] if s["uri"] == API_SKILL)
            for resource in skill["resources"]:
                read = await request(session, "resources/read", uri=resource["uri"])
                data = content_bytes(read)
                assert len(data) == resource["size"]
                assert digest(data) == resource["digest"]
        assert_matches_schema("ListSkillsResult", result)
        assert sorted(s["uri"] for s in result["skills"]) == skill_uris()
