"""Serve the bundled Deepgram skills over the MCP Skills extension.

The extension (``io.modelcontextprotocol/skills``) lets an MCP server publish
Agent Skills next to its tools. Each file of a skill is an ordinary MCP
resource under a ``skill://`` URI, read with ``resources/read``. Two extra
methods, ``skills/list`` and ``skills/get``, return an entry per skill that
carries its frontmatter and a manifest of its files with digests.

Specification:
https://github.com/modelcontextprotocol/ext-skills/blob/main/specification/beta/skills.mdx

The skills themselves are a copy of https://github.com/deepgram/skills, kept in
``bundled_skills/`` by ``scripts/sync_skills.py``. They are read from the
installed package, so they are served without any network access.

The MCP SDK release this package runs on has no support for the extension, so
the two methods are registered here as custom request handlers. When the SDK
ships its own, ``attach`` is the only function that needs to change.
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

import yaml

if TYPE_CHECKING:
    from importlib.abc import Traversable

    from mcp.server.lowlevel import Server

EXTENSION_ID = "io.modelcontextprotocol/skills"

# Limits the specification sets for one skill. Every conforming host accepts a
# skill within them; a larger skill may be refused.
MAX_FILES_PER_SKILL = 512
MAX_BYTES_PER_SKILL = 16 * 1024 * 1024

# Cache hints sent with every result. The skills are the same for every caller,
# and they only change when the package is upgraded, so results are public. The
# five minute lifetime bounds how long a host keeps a listing from before an
# upgrade. Hosts verify each file against its digest whatever the hint says.
CACHE_TTL_MS = 300_000
CACHE_SCOPE: Literal["public", "private"] = "public"

INVALID_PARAMS = -32602

# Written next to the bundled skills by scripts/sync_skills.py. Its "files"
# object has one key for every file that was copied from deepgram/skills.
SOURCE_FILE = "SOURCE.json"

# The frontmatter block, including the line break that ends its last line. A
# block scalar on the last line (`description: >`) only keeps its final newline
# when that line break is parsed with it, which is what other YAML parsers
# give for the same file. Hosts compare their parse with ours field by field.
_FRONTMATTER = re.compile(
    r"\A\ufeff?---[ \t]*\r?\n(.*?\r?\n)---[ \t]*(?:\r?\n|\Z)", re.S
)


@dataclass(frozen=True)
class SkillFile:
    """One file of a skill, holding the exact bytes that are served."""

    uri: str
    path: str
    data: bytes
    mime_type: str

    @property
    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(self.data).hexdigest()

    @property
    def size(self) -> int:
        return len(self.data)

    @property
    def text(self) -> str | None:
        """The content as text, or None when the bytes are not valid UTF-8.

        Decoding is strict and keeps a byte order mark, so encoding the text
        again gives back the bytes the digest covers.
        """
        try:
            return self.data.decode("utf-8")
        except UnicodeDecodeError:
            return None


@dataclass(frozen=True)
class Skill:
    """A skill: its SKILL.md URI, its frontmatter and all of its files."""

    uri: str
    frontmatter: dict[str, Any]
    files: tuple[SkillFile, ...]

    def entry(self) -> dict[str, Any]:
        """The ``Skill`` entry returned by ``skills/list`` and ``skills/get``."""
        return {
            "uri": self.uri,
            "frontmatter": self.frontmatter,
            "resources": [
                {"uri": file.uri, "digest": file.digest, "size": file.size}
                for file in self.files
            ],
        }


class SkillCatalog:
    """The skills this server serves, loaded once and held in memory."""

    def __init__(self, skills: list[Skill]) -> None:
        self.skills = skills
        self._skills = {skill.uri: skill for skill in skills}
        self._files = {file.uri: file for skill in skills for file in skill.files}

    @classmethod
    def bundled(cls) -> SkillCatalog:
        """Load the skills that ship inside this package."""
        return cls.load(resources.files("deepgram_mcp") / "bundled_skills")

    @classmethod
    def load(cls, root: Traversable) -> SkillCatalog:
        """Load a bundle: the directory ``scripts/sync_skills.py`` writes.

        Only the files recorded in the bundle's SOURCE.json are served.
        Anything else found under ``root`` is not part of deepgram/skills: pip,
        for one, writes a ``__pycache__`` next to any Python file it installs.

        Raises:
            OSError: SOURCE.json cannot be read, for example it does not exist.
            ValueError: SOURCE.json is not JSON or does not list the bundle's
                files, a recorded file does not exist, or a skill breaks a
                rule of the specification (see ``from_files``).
        """
        source = json.loads((root / SOURCE_FILE).read_text(encoding="utf-8"))
        recorded = source.get("files") if isinstance(source, dict) else None
        if not isinstance(recorded, dict):
            raise ValueError(f"{SOURCE_FILE} does not list the bundle's files")
        files: dict[str, bytes] = {}
        for listed in recorded:
            entry = root.joinpath(*listed.split("/"))
            if not entry.is_file():
                raise ValueError(f"Skill file {listed!r} is missing")
            files[listed] = entry.read_bytes()
        return cls.from_files(files)

    @classmethod
    def from_files(cls, files: Mapping[str, bytes]) -> SkillCatalog:
        """Build a catalog from file contents, checking every skill.

        This is the one place the rules for a skill are applied. The server
        goes through it when it loads its bundle, and ``scripts/sync_skills.py``
        goes through it before it writes one.

        Args:
            files: The content of every file, keyed by ``<skill>/<path>`` with
                ``/`` separators.

        Raises:
            ValueError: A file is not inside a skill directory, or a skill
                breaks a rule of the specification: for example it has no
                SKILL.md, or its directory name differs from the name in its
                frontmatter.
        """
        by_skill: dict[str, dict[str, bytes]] = {}
        for location, data in files.items():
            skill_name, _, path = location.partition("/")
            if not skill_name or not path:
                raise ValueError(f"Skill file {location!r} is not in a skill directory")
            by_skill.setdefault(skill_name, {})[path] = data
        return cls([_load_skill(name, by_skill[name]) for name in sorted(by_skill)])

    def get_skill(self, uri: str) -> Skill | None:
        return self._skills.get(uri)

    def get_file(self, uri: str) -> SkillFile | None:
        return self._files.get(uri)

    @property
    def files(self) -> list[SkillFile]:
        return list(self._files.values())


def _load_skill(name: str, contents: Mapping[str, bytes]) -> Skill:
    paths = sorted(contents, key=lambda path: (path != "SKILL.md", path))
    if not paths or paths[0] != "SKILL.md":
        raise ValueError(f"Skill {name!r} has no SKILL.md")

    files = tuple(
        SkillFile(
            uri=_uri(name, path),
            path=path,
            data=contents[path],
            mime_type=_mime_type(path),
        )
        for path in paths
    )
    if len(files) > MAX_FILES_PER_SKILL:
        raise ValueError(f"Skill {name!r} has more than {MAX_FILES_PER_SKILL} files")
    if sum(file.size for file in files) > MAX_BYTES_PER_SKILL:
        raise ValueError(f"Skill {name!r} is larger than {MAX_BYTES_PER_SKILL} bytes")

    frontmatter = _parse_frontmatter(name, files[0])
    if frontmatter["name"] != name:
        raise ValueError(
            f"Skill directory {name!r} does not match the name in its frontmatter, "
            f"{frontmatter['name']!r}"
        )
    return Skill(uri=files[0].uri, frontmatter=frontmatter, files=files)


def _uri(skill_name: str, path: str) -> str:
    segments = [skill_name, *path.split("/")]
    return "skill://" + "/".join(quote(segment, safe="") for segment in segments)


def _mime_type(path: str) -> str:
    if path.lower().endswith((".md", ".markdown")):
        return "text/markdown"
    return mimetypes.guess_type(path)[0] or "application/octet-stream"


class _FrontmatterLoader(yaml.SafeLoader):
    """Reads frontmatter the way a YAML 1.2 parser does.

    PyYAML implements YAML 1.1, where ``yes``, ``NO`` and ``on`` are booleans,
    ``0755`` is octal, ``12:30:00`` is a number and ``2026-01-01`` is a date.
    The parsers hosts use follow YAML 1.2, where all of those are strings or
    plain decimals. A host parses the SKILL.md it reads and compares the result
    with the entry field by field, and refuses the skill on any difference, so
    the entry has to be what a YAML 1.2 parser gives.

    This loader replaces PyYAML's rules for plain scalars with those of the
    YAML 1.2 core schema. It also refuses duplicate keys, which YAML 1.2 parsers
    reject, and keys that are not strings, which JSON cannot carry.
    """

    # Start from no rules; the ones below are added to this class only.
    yaml_implicit_resolvers: dict[Any, Any] = {}

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> Any:
        seen: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str):
                raise yaml.constructor.ConstructorError(
                    None, None, f"key {key!r} is not a string", key_node.start_mark
                )
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"key {key!r} is duplicated", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep)


def _construct_int(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> int:
    value = loader.construct_scalar(node)
    if value.startswith("0o"):
        return int(value[2:], 8)
    if value.startswith("0x"):
        return int(value[2:], 16)
    return int(value)


def _construct_float(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> float:
    value = loader.construct_scalar(node).lower()
    if value.endswith(".nan"):
        return float("nan")
    if value.endswith(".inf"):
        return float("-inf") if value.startswith("-") else float("inf")
    return float(value)


for _tag, _pattern in (
    ("null", r"^(?:~|null|Null|NULL|)$"),
    ("bool", r"^(?:true|True|TRUE|false|False|FALSE)$"),
    ("int", r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"),
    (
        "float",
        r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$",
    ),
):
    _FrontmatterLoader.add_implicit_resolver(
        f"tag:yaml.org,2002:{_tag}", re.compile(_pattern), None
    )
_FrontmatterLoader.add_constructor("tag:yaml.org,2002:int", _construct_int)
_FrontmatterLoader.add_constructor("tag:yaml.org,2002:float", _construct_float)


def _parse_frontmatter(name: str, skill_md: SkillFile) -> dict[str, Any]:
    """Parse the YAML frontmatter of a SKILL.md into a JSON object."""
    text = skill_md.text
    match = _FRONTMATTER.match(text) if text is not None else None
    if match is None:
        raise ValueError(f"Skill {name!r}: SKILL.md does not start with frontmatter")
    try:
        # _FrontmatterLoader is a SafeLoader: it builds plain data only.
        frontmatter = yaml.load(match.group(1), Loader=_FrontmatterLoader)
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or str(exc)
        raise ValueError(
            f"Skill {name!r}: frontmatter is not valid: {problem}"
        ) from exc
    if not isinstance(frontmatter, dict):
        raise ValueError(f"Skill {name!r}: frontmatter is not a mapping")
    for field in ("name", "description"):
        if not isinstance(frontmatter.get(field), str):
            raise ValueError(f"Skill {name!r}: frontmatter has no string {field!r}")
    try:
        # Some YAML values have no JSON form: an infinite number, or a value
        # with an explicit tag such as !!binary. Fail here rather than when a
        # client asks for the entry.
        json.dumps(frontmatter, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Skill {name!r}: frontmatter is not JSON: {exc}") from exc
    return frontmatter


def attach(server: Server[Any], catalog: SkillCatalog) -> None:
    """Make ``server`` serve ``catalog`` over the Skills extension.

    Declares the extension, and registers ``skills/list``, ``skills/get``,
    ``resources/list``, ``resources/templates/list`` and ``resources/read``.
    Registering ``resources/list``
    is what makes the SDK declare the ``resources`` capability, which the
    extension requires. It also shows the skill files to clients that do not
    know the extension, as ordinary resources.
    """
    import mcp.types as types
    from mcp.shared.exceptions import MCPError

    class GetSkillRequestParams(types.RequestParams):
        uri: str

    def cache_hints() -> dict[str, Any]:
        return {"ttlMs": CACHE_TTL_MS, "cacheScope": CACHE_SCOPE}

    def reject_cursor(params: types.PaginatedRequestParams) -> None:
        # Every listing fits in one page, so no cursor is ever handed out.
        if params.cursor is not None:
            raise MCPError(code=INVALID_PARAMS, message="Invalid cursor")

    async def list_skills(
        ctx: Any, params: types.PaginatedRequestParams
    ) -> dict[str, Any]:
        reject_cursor(params)
        return {
            "resultType": "complete",
            "skills": [skill.entry() for skill in catalog.skills],
            **cache_hints(),
        }

    async def get_skill(ctx: Any, params: GetSkillRequestParams) -> dict[str, Any]:
        skill = catalog.get_skill(params.uri)
        if skill is None:
            raise MCPError(
                code=INVALID_PARAMS, message=f"No skill is served at {params.uri}"
            )
        return {"resultType": "complete", "skill": skill.entry(), **cache_hints()}

    async def list_resources(
        ctx: Any, params: types.PaginatedRequestParams
    ) -> types.ListResourcesResult:
        reject_cursor(params)
        listed = []
        for skill in catalog.skills:
            for file in skill.files:
                is_skill_md = file.uri == skill.uri
                listed.append(
                    types.Resource(
                        uri=file.uri,
                        name=skill.frontmatter["name"] if is_skill_md else file.path,
                        description=(
                            skill.frontmatter["description"] if is_skill_md else None
                        ),
                        mime_type=file.mime_type,
                        size=file.size,
                    )
                )
        return types.ListResourcesResult(
            resources=listed, ttl_ms=CACHE_TTL_MS, cache_scope=CACHE_SCOPE
        )

    async def list_resource_templates(
        ctx: Any, params: types.PaginatedRequestParams
    ) -> types.ListResourceTemplatesResult:
        # There are none: every skill file is a fixed resource. A client that
        # sees the resources capability may still ask.
        reject_cursor(params)
        return types.ListResourceTemplatesResult(
            resource_templates=[], ttl_ms=CACHE_TTL_MS, cache_scope=CACHE_SCOPE
        )

    async def read_resource(
        ctx: Any, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        file = catalog.get_file(params.uri)
        if file is None:
            raise MCPError(
                code=INVALID_PARAMS, message=f"Resource not found: {params.uri}"
            )
        text = file.text
        contents: types.TextResourceContents | types.BlobResourceContents
        if text is not None:
            contents = types.TextResourceContents(
                uri=file.uri, mime_type=file.mime_type, text=text
            )
        else:
            contents = types.BlobResourceContents(
                uri=file.uri,
                mime_type=file.mime_type,
                blob=base64.b64encode(file.data).decode("ascii"),
            )
        return types.ReadResourceResult(
            contents=[contents], ttl_ms=CACHE_TTL_MS, cache_scope=CACHE_SCOPE
        )

    server.extensions[EXTENSION_ID] = {}
    server.add_request_handler("skills/list", types.PaginatedRequestParams, list_skills)
    server.add_request_handler("skills/get", GetSkillRequestParams, get_skill)
    server.add_request_handler(
        "resources/list", types.PaginatedRequestParams, list_resources
    )
    server.add_request_handler(
        "resources/templates/list",
        types.PaginatedRequestParams,
        list_resource_templates,
    )
    server.add_request_handler(
        "resources/read", types.ReadResourceRequestParams, read_resource
    )
