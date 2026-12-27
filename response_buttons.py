"""Parse inline button declarations from generated responses."""

from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import urlsplit


MAX_BUTTONS_PER_ROW = 8
MAX_BUTTON_ROWS = 20
MAX_ACTION_CHARS = 30
MAX_CALLBACK_DATA_BYTES = 64
ACTION_CALLBACK_PREFIX = "ai_btn:"
ACTION_CALLBACK_ID_SEPARATOR = "|"
ACTION_CALLBACK_ID_WIDTH = 2
ACTION_CALLBACK_ID_SUFFIX = (
    f"{ACTION_CALLBACK_ID_SEPARATOR}{'0' * ACTION_CALLBACK_ID_WIDTH}"
)
BUTTON_RE = re.compile(r"\[([^\]\n]{1,64})\]\((.+)\)")
ESCAPED_ACTION_BULLET_RE = re.compile(
    r"\\-\s+\[([^\]\n]{1,64})\]\\\(btn:([^\)\n]*)\)"
)
TEST_START_DIRECTIVE_RE = re.compile(
    r"(?<![:\w])\[?\s*(?:START|RUN)\\?_TEST\s*\]?(?!\w)",
    re.IGNORECASE,
)
_ACTION_CALLBACK_ID_RE = re.compile(
    rf"{re.escape(ACTION_CALLBACK_ID_SEPARATOR)}"
    rf"([0-9a-f]{{{ACTION_CALLBACK_ID_WIDTH}}})$"
)

MAIN_TOPIC_ACTIONS = frozenset({
    "svc:topic:main",
    "svc:topic:0",
    "svc:reset_topic",
})

MAX_TOPIC_ID = 2_147_483_647
# Resource ceiling for a single unprompted AI-to-AI autonomous kickoff chain
# (separate from exact graph cycle detection). Allows deep multi-stage acyclic
# pipelines (up to 10 hops per single user message) while bounding runaway LLM cost.
MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS = 10

_FENCE_MARKER_RE = re.compile(r"^(`{3,}|~{3,})")
_VALID_SWITCH_TOPIC_LINE_RE = re.compile(
    r"^[ ]{0,3}\[SWITCH_TOPIC:[ \t]*(MAIN|[1-9][0-9]{0,9})\][ \t]*$"
)
_ANY_SWITCH_TOPIC_LINE_RE = re.compile(
    r"^[ \t]*(?:\[[ \t]*SWITCH_TOPIC\b[^\n]*|SWITCH_TOPIC[ \t]*:[^\n]*)$",
    re.IGNORECASE,
)
_SWITCH_TOPIC_BRACKET_LABEL_RE = re.compile(r"^SWITCH_TOPIC\b", re.IGNORECASE)

CONFLICTING_NAVIGATION_BUTTON_ACTIONS = frozenset({
    *MAIN_TOPIC_ACTIONS,
    "topics",
    "svc:topics",
    "start_test",
    "new_dialogue",
    "svc:reset",
})


@dataclass(frozen=True)
class TopicSwitchDirective:
    target_kind: str  # "topic" | "main"
    topic_id: int | None = None
    raw_directive: str = ""

    @property
    def target_scope_key(self) -> int:
        return 0 if self.target_kind == "main" else int(self.topic_id or 0)


@dataclass(frozen=True)
class TopicSwitchExtraction:
    clean_text: str
    directive: TopicSwitchDirective | None = None
    had_switch_directive: bool = False
    conflict_reason: str | None = None


def normalize_topic_scope_key(topic_id: int | None) -> int:
    if topic_id is None:
        return 0
    return int(topic_id) if int(topic_id) > 0 else 0


@dataclass(frozen=True)
class AutoNavigationChain:
    """Tracks one autonomous AI-driven topic navigation chain initiated by a user turn.

    Separates:
    1. Exact cycle detection (``visited_scopes`` path within the current unprompted chain),
    2. Finite resource budget for one autonomous chain (``autonomous_hops < max_hops``),
    3. Fresh reset on every real user message via ``AutoNavigationChain.from_user_turn(...)``.
    """

    visited_scopes: tuple[int, ...] = ()
    autonomous_hops: int = 0

    @classmethod
    def from_user_turn(cls, current_topic_id: int | None) -> "AutoNavigationChain":
        return cls(
            visited_scopes=(normalize_topic_scope_key(current_topic_id),),
            autonomous_hops=0,
        )

    def with_current_scope(self, current_topic_id: int | None) -> "AutoNavigationChain":
        key = normalize_topic_scope_key(current_topic_id)
        if not self.visited_scopes:
            return AutoNavigationChain(visited_scopes=(key,), autonomous_hops=self.autonomous_hops)
        if self.visited_scopes[-1] == key:
            return self
        return AutoNavigationChain(
            visited_scopes=(*self.visited_scopes, key),
            autonomous_hops=self.autonomous_hops,
        )

    def check_transition(
        self,
        current_topic_id: int | None,
        directive: TopicSwitchDirective,
        *,
        max_hops: int = MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS,
    ) -> str:
        normalized_chain = self.with_current_scope(current_topic_id)
        current_key = normalize_topic_scope_key(current_topic_id)
        target_key = directive.target_scope_key
        if target_key == current_key:
            return "already_current"
        if target_key in normalized_chain.visited_scopes:
            return "cycle_detected"
        if normalized_chain.autonomous_hops >= max_hops:
            return "resource_limit_exceeded"
        return "allowed"

    def advance(
        self,
        current_topic_id: int | None,
        directive: TopicSwitchDirective,
    ) -> "AutoNavigationChain":
        normalized_chain = self.with_current_scope(current_topic_id)
        target_key = directive.target_scope_key
        return AutoNavigationChain(
            visited_scopes=(*normalized_chain.visited_scopes, target_key),
            autonomous_hops=normalized_chain.autonomous_hops + 1,
        )

    def to_resume_dict(self) -> dict[str, object]:
        return {
            "auto_nav_visited_scopes": list(self.visited_scopes),
            "auto_nav_autonomous_hops": int(self.autonomous_hops),
        }

    @classmethod
    def from_resume_dict(
        cls,
        data: dict[str, object] | None,
        *,
        fallback_topic_id: int | None = None,
    ) -> "AutoNavigationChain":
        if not isinstance(data, dict):
            return cls.from_user_turn(fallback_topic_id)
        raw_scopes = data.get("auto_nav_visited_scopes")
        raw_hops = data.get("auto_nav_autonomous_hops", 0)
        scopes: list[int] = []
        if isinstance(raw_scopes, (list, tuple)):
            for item in raw_scopes:
                if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                    scopes.append(item)
        hops = int(raw_hops) if isinstance(raw_hops, int) and not isinstance(raw_hops, bool) and raw_hops >= 0 else 0
        if not scopes:
            scopes = [normalize_topic_scope_key(fallback_topic_id)]
        return cls(visited_scopes=tuple(scopes), autonomous_hops=hops)


@dataclass(frozen=True)
class ResponseButton:
    text: str
    kind: str
    value: str


def build_action_callback_data(action: str, button_index: int | None = None) -> str:
    """Build a legacy or collision-safe Telegram callback payload."""
    callback_data = f"{ACTION_CALLBACK_PREFIX}{action}"
    if button_index is None:
        if len(callback_data.encode("utf-8")) > MAX_CALLBACK_DATA_BYTES:
            raise ValueError("action callback data exceeds Telegram's 64-byte limit")
        return callback_data
    if not isinstance(button_index, int) or not 0 <= button_index <= 0xFF:
        raise ValueError("button_index must fit into the two-digit callback identity")
    callback_data = (
        f"{callback_data}{ACTION_CALLBACK_ID_SEPARATOR}"
        f"{button_index:0{ACTION_CALLBACK_ID_WIDTH}x}"
    )
    if len(callback_data.encode("utf-8")) > MAX_CALLBACK_DATA_BYTES:
        raise ValueError("action callback data exceeds Telegram's 64-byte limit")
    return callback_data


def split_action_callback_data(callback_data: str) -> tuple[str, int | None]:
    """Return the action and optional generated per-button identity."""
    if not isinstance(callback_data, str) or not callback_data.startswith(ACTION_CALLBACK_PREFIX):
        return callback_data, None
    payload = callback_data[len(ACTION_CALLBACK_PREFIX):]
    match = _ACTION_CALLBACK_ID_RE.search(payload)
    if not match:
        return payload, None
    return payload[:match.start()], int(match.group(1), 16)


def _sanitize_ai_button_fragment(value: str | None) -> str:
    value = value if isinstance(value, str) else ""
    value = value.replace("\\", "\\\\")
    value = re.sub(r"[\r\n\t]+", " ", value)
    for character in ('"', "[", "]", "(", ")"):
        value = value.replace(character, f"\\{character}")
    return value


def build_ai_button_system_message(button_text: str | None, action: str) -> str:
    return (
        '[СИСТЕМНОЕ СООБЩЕНИЕ: Пользователь нажал кнопку '
        f'"{_sanitize_ai_button_fragment(button_text)}" '
        f'({_sanitize_ai_button_fragment(action)})]'
    )


def _is_valid_action(action: str) -> bool:
    if not 1 <= len(action) <= MAX_ACTION_CHARS:
        return False
    if not all(char.isprintable() for char in action):
        return False
    if any(char in "[]()|" for char in action):
        return False
    return len(
        f"{ACTION_CALLBACK_PREFIX}{action}{ACTION_CALLBACK_ID_SUFFIX}"
        .encode("utf-8")
    ) <= MAX_CALLBACK_DATA_BYTES


def _clean_part(part: str) -> str:
    p = part.strip()
    while len(p) >= 2:
        if (p.startswith("**") and p.endswith("**")) or (p.startswith("__") and p.endswith("__")):
            p = p[2:-2].strip()
        elif (p.startswith("*") and p.endswith("*")) or (p.startswith("_") and p.endswith("_")) or (p.startswith("`") and p.endswith("`")) or (p.startswith("~") and p.endswith("~")):
            p = p[1:-1].strip()
        else:
            break
    return p


COMMON_PLAIN_BUTTON_WORDS = frozenset({
    "дальше", "далее", "продолжить", "начать", "погнали", "вперед", "вперёд", "готово", "понятно", "ок", "хорошо"
})


def _button_from_target(text: str, target: str) -> ResponseButton | None:
    cleaned_target = target.strip()
    if not cleaned_target or "|" in cleaned_target:
        return None
    if cleaned_target.lower().startswith("btn:"):
        action = cleaned_target[4:]
        if not _is_valid_action(action):
            return None
        return ResponseButton(text=text, kind="action", value=action)

    try:
        parsed_url = urlsplit(cleaned_target)
    except ValueError:
        return None
    if (
        parsed_url.scheme.lower() not in {"http", "https"}
        or not parsed_url.netloc
        or any(char.isspace() for char in cleaned_target)
    ):
        return None
    return ResponseButton(text=text, kind="url", value=cleaned_target)


def _parse_button_part(part: str) -> ResponseButton | None:
    cleaned_part = _clean_part(part)
    if not cleaned_part or "|" in cleaned_part:
        return None

    match = BUTTON_RE.fullmatch(cleaned_part)
    if match:
        text = _clean_part(match.group(1))
        if not text:
            return None
        return _button_from_target(text, match.group(2))

    bracket_match = re.fullmatch(r"\[([^\]\n]{1,64})\]", cleaned_part)
    if bracket_match:
        text = _clean_part(bracket_match.group(1))
        if _SWITCH_TOPIC_BRACKET_LABEL_RE.match(text):
            return None
        if text and _is_valid_action(text):
            return ResponseButton(text=text, kind="action", value=text)
        return None

    word = cleaned_part.strip()
    if word.lower() in COMMON_PLAIN_BUTTON_WORDS and _is_valid_action(word):
        return ResponseButton(text=word, kind="action", value=word)
    return None


def _split_button_line(line: str) -> tuple[list[str], list[str]]:
    parts: list[str] = []
    separators: list[str] = []
    part_start = 0
    position = 0
    in_label = False
    target_depth = 0
    while position < len(line):
        char = line[position]
        if in_label:
            if char == "]":
                in_label = False
            position += 1
            continue
        if target_depth:
            if char == "(":
                target_depth += 1
            elif char == ")":
                target_depth -= 1
            position += 1
            continue
        if char == "[":
            in_label = True
            position += 1
            continue
        if char == "(":
            target_depth = 1
            position += 1
            continue
        if char.isspace():
            separator_start = position
            while position < len(line) and line[position].isspace():
                position += 1
            if position == len(line):
                break
            if line[position] == "|":
                parts.append(line[part_start:separator_start])
                separators.append("|")
                position += 1
                while position < len(line) and line[position].isspace():
                    position += 1
                part_start = position
            else:
                parts.append(line[part_start:separator_start])
                separators.append(" ")
                part_start = position
            continue
        if char == "|":
            parts.append(line[part_start:position])
            separators.append("|")
            position += 1
            while position < len(line) and line[position].isspace():
                position += 1
            part_start = position
            continue
        position += 1
    parts.append(line[part_start:])
    return parts, separators


def _parse_button_row(line: str) -> list[list[ResponseButton]] | None:
    cleaned_line = _clean_part(line)
    if not cleaned_line:
        return None

    parts, separators = _split_button_line(cleaned_line)
    if len(parts) != len(separators) + 1:
        return None
    if any(
        separators[index] == " "
        and (
            not _clean_part(parts[index]).startswith("[")
            or not _clean_part(parts[index + 1]).startswith("[")
        )
        for index in range(len(separators))
    ):
        return None
    rows: list[list[ResponseButton]] = [[]]
    for index, part in enumerate(parts):
        button = _parse_button_part(part)
        if button is None:
            return None
        rows[-1].append(button)
        if len(rows[-1]) > MAX_BUTTONS_PER_ROW:
            return None
        if index < len(separators) and separators[index] == " ":
            if len(rows) >= MAX_BUTTON_ROWS:
                return None
            rows.append([])
    return rows


def _normalize_button_declaration_line(line: str) -> str | None:
    candidate = line.strip()
    if not candidate or _is_inline_code_line(candidate):
        return None
    if _parse_button_row(candidate):
        return candidate

    escaped_action = ESCAPED_ACTION_BULLET_RE.fullmatch(candidate)
    if not escaped_action:
        return None

    normalized = f"[{escaped_action.group(1)}](btn:{escaped_action.group(2)})"
    parsed = _parse_button_row(normalized)
    if not parsed:
        return None
    return normalized


INLINE_ACTION_CANDIDATE_RE = re.compile(r"\[([^\]\n]{1,64})\]\(\s*btn:([^\)\n]*)\)")
INLINE_CODE_SPAN_RE = re.compile(r"`+[^`\n]+`+")
INLINE_SEPARATOR_RE = re.compile(
    r"^\s*(?:[,;|]\s*)?(?:(?:или|or)\b\s*)?$",
    re.IGNORECASE,
)


def _is_inline_code_line(line: str) -> bool:
    return len(line) >= 2 and line.startswith("`") and line.endswith("`") and not line.startswith("```")


def _extract_inline_action_buttons(
    line: str,
    remaining_row_budget: int,
) -> tuple[str, list[list[ResponseButton]]]:
    if not re.search(r"\(\s*btn:", line) or remaining_row_budget <= 0:
        return line, []

    code_spans = [(m.start(), m.end()) for m in INLINE_CODE_SPAN_RE.finditer(line)]

    def is_in_code(start: int, end: int) -> bool:
        return any(c_start <= start and end <= c_end for c_start, c_end in code_spans)

    btn_marker_count = sum(
        1
        for m in re.finditer(r"\(\s*btn:", line)
        if not is_in_code(m.start(), m.end())
    )
    if btn_marker_count == 0:
        return line, []

    raw_matches = [
        m
        for m in INLINE_ACTION_CANDIDATE_RE.finditer(line)
        if not is_in_code(m.start(), m.end())
    ]

    # If any unescaped button declaration is malformed or unclosed, do not perform partial extraction
    if len(raw_matches) != btn_marker_count:
        return line, []

    valid_buttons: list[tuple[re.Match[str], ResponseButton]] = []
    for m in raw_matches:
        preceding = line[:m.start()]
        if preceding.endswith("\\") or preceding.endswith(("\\n", "\\r\\n")):
            return line, []
        button = _parse_button_part(m.group(0))
        if button is None or button.kind != "action":
            return line, []
        valid_buttons.append((m, button))

    if re.search(r"</?[a-zA-Z][^>]*>", line):
        return line, []

    if len(valid_buttons) < 2:
        return line, []

    # Check contiguous cluster: between adjacent action buttons only allowed separators are permitted
    for i in range(len(valid_buttons) - 1):
        prev_m = valid_buttons[i][0]
        next_m = valid_buttons[i + 1][0]
        sep = line[prev_m.end():next_m.start()]
        if not INLINE_SEPARATOR_RE.fullmatch(sep):
            # Arbitrary prose between button declarations -> leave line intact without partial extraction
            return line, []

    rows: list[list[ResponseButton]] = [[valid_buttons[0][1]]]
    for i in range(1, len(valid_buttons)):
        prev_m = valid_buttons[i - 1][0]
        curr_m = valid_buttons[i][0]
        btn = valid_buttons[i][1]
        sep = line[prev_m.end():curr_m.start()]
        if "|" in sep:
            rows[-1].append(btn)
            if len(rows[-1]) > MAX_BUTTONS_PER_ROW:
                return line, []
        else:
            if len(rows) >= MAX_BUTTON_ROWS:
                return line, []
            rows.append([btn])

    if len(rows) > remaining_row_budget:
        return line, []

    first_m = valid_buttons[0][0]
    last_m = valid_buttons[-1][0]
    prefix = line[:first_m.start()].rstrip(" \t")
    suffix = line[last_m.end():].lstrip(" \t")

    if prefix and suffix:
        if suffix[0] in ".,!?:;)":
            clean_line = f"{prefix}{suffix}"
        else:
            clean_line = f"{prefix} {suffix}"
    elif prefix:
        clean_line = prefix
    else:
        clean_line = suffix

    clean_line = re.sub(r"[ \t]+", " ", clean_line).strip(" \t")
    clean_line = re.sub(r"\s+([.,!?:;])", r"\1", clean_line)

    return clean_line, rows


def extract_response_buttons(text: str | None) -> tuple[str, list[list[ResponseButton]]]:
    """Remove standalone button rows and return their platform-neutral description."""
    source = text or ""
    clean_lines: list[str] = []
    rows: list[list[ResponseButton]] = []
    fenced_code_marker: str | None = None
    for line in source.splitlines():
        stripped_line = line.strip()
        if stripped_line.startswith(("```", "~~~")):
            marker = stripped_line[:3]
            clean_lines.append(line)
            if fenced_code_marker is None:
                fenced_code_marker = marker
            elif marker == fenced_code_marker:
                fenced_code_marker = None
            continue
        if fenced_code_marker is not None:
            clean_lines.append(line)
            continue
        if _is_inline_code_line(stripped_line):
            clean_lines.append(line)
            continue
        normalized_line = _normalize_button_declaration_line(line)
        parsed = _parse_button_row(normalized_line) if normalized_line is not None and len(rows) < MAX_BUTTON_ROWS else None
        if parsed and len(rows) + len(parsed) <= MAX_BUTTON_ROWS:
            rows.extend(parsed)
            continue

        clean_inline_line, inline_rows = _extract_inline_action_buttons(
            line,
            remaining_row_budget=MAX_BUTTON_ROWS - len(rows),
        )
        if inline_rows:
            rows.extend(inline_rows)
            if clean_inline_line:
                clean_lines.append(clean_inline_line)
        else:
            clean_lines.append(line)

    clean_text = "\n".join(clean_lines).strip()
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text)
    return clean_text, rows


def extract_test_start_directive(text: str | None) -> tuple[bool, str]:
    """Extract a standalone test directive without executing btn:start_test buttons."""
    raw = text or ""
    has_directive = bool(TEST_START_DIRECTIVE_RE.search(raw))
    if not has_directive:
        return False, raw.strip()
    clean_text = TEST_START_DIRECTIVE_RE.sub("", raw)
    clean_text = re.sub(r"\s+([.,!?;:])", r"\1", clean_text)
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text)
    return True, clean_text.strip(" \t\r\n-—–:;")


def extract_topic_switch_directive(text: str | None) -> TopicSwitchExtraction:
    """Extract and validate standalone ``[SWITCH_TOPIC: <ID|MAIN>]`` AI directives.

    Rules:
    - Never executes directives inside fenced code blocks (````` / ``~~~``),
      inline code lines (`` `...` ``), indented code blocks (4+ spaces / tab),
      markdown blockquotes (``> ...``), or inline prose/quotes/examples.
    - Valid standalone directive syntax: ``[SWITCH_TOPIC: <positive_int>]`` or
      ``[SWITCH_TOPIC: MAIN]`` (up to 3 leading spaces allowed).
    - Malformed standalone ``SWITCH_TOPIC`` service lines are stripped from
      user-visible output so raw service syntax never leaks, and flagged via
      ``conflict_reason`` so user state is never mutated.
    - Multiple ``SWITCH_TOPIC`` directives in one response are all stripped and
      rejected via ``conflict_reason='multiple_switch_directives'``.
    """
    source = text or ""
    if not source:
        return TopicSwitchExtraction(clean_text="")

    clean_lines: list[str] = []
    valid_directives: list[TopicSwitchDirective] = []
    invalid_count = 0
    fenced_code_marker: str | None = None

    for line in source.splitlines():
        stripped_line = line.strip()
        fence_match = _FENCE_MARKER_RE.match(stripped_line)
        if fence_match:
            marker = fence_match.group(1)
            clean_lines.append(line)
            if fenced_code_marker is None:
                fenced_code_marker = marker
            elif (
                marker[0] == fenced_code_marker[0]
                and len(marker) >= len(fenced_code_marker)
                and stripped_line == marker
            ):
                fenced_code_marker = None
            continue

        if fenced_code_marker is not None:
            clean_lines.append(line)
            continue

        if (
            _is_inline_code_line(stripped_line)
            or stripped_line.startswith(">")
            or line.startswith(("\t", "    "))
        ):
            clean_lines.append(line)
            continue

        valid_match = _VALID_SWITCH_TOPIC_LINE_RE.fullmatch(line)
        if valid_match:
            raw_param = valid_match.group(1)
            if raw_param == "MAIN":
                valid_directives.append(
                    TopicSwitchDirective(
                        target_kind="main",
                        topic_id=None,
                        raw_directive=stripped_line,
                    )
                )
            else:
                topic_id = int(raw_param)
                if 1 <= topic_id <= MAX_TOPIC_ID:
                    valid_directives.append(
                        TopicSwitchDirective(
                            target_kind="topic",
                            topic_id=topic_id,
                            raw_directive=stripped_line,
                        )
                    )
                else:
                    invalid_count += 1
            continue

        if _ANY_SWITCH_TOPIC_LINE_RE.fullmatch(line):
            invalid_count += 1
            continue

        clean_lines.append(line)

    if not valid_directives and invalid_count == 0:
        return TopicSwitchExtraction(clean_text=source)

    cleaned = "\n".join(clean_lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    if invalid_count > 0:
        reason = (
            "conflicting_invalid_switch_directive"
            if valid_directives
            else "invalid_switch_directive"
        )
        return TopicSwitchExtraction(
            clean_text=cleaned,
            directive=None,
            had_switch_directive=True,
            conflict_reason=reason,
        )

    if len(valid_directives) > 1:
        return TopicSwitchExtraction(
            clean_text=cleaned,
            directive=None,
            had_switch_directive=True,
            conflict_reason="multiple_switch_directives",
        )

    return TopicSwitchExtraction(
        clean_text=cleaned,
        directive=valid_directives[0],
        had_switch_directive=True,
        conflict_reason=None,
    )


def strip_topic_switch_directives(text: str | None) -> str:
    """Remove standalone ``SWITCH_TOPIC`` service lines without executing navigation."""
    return extract_topic_switch_directive(text).clean_text


def is_conflicting_navigation_button(button: ResponseButton) -> bool:
    """Return True if an AI button triggers topic/reset/test navigation that conflicts with auto-switch."""
    if button.kind != "action":
        return False
    action = button.value.strip()
    if action.startswith("action:"):
        action = action[7:].strip()
    if action in CONFLICTING_NAVIGATION_BUTTON_ACTIONS:
        return True
    if action.startswith("svc:topic:") and len(action) > 10:
        return True
    if action.startswith("topic_") and action[6:].isdigit():
        return True
    return False


def has_conflicting_navigation_buttons(rows: list[list[ResponseButton]]) -> bool:
    return any(
        is_conflicting_navigation_button(btn)
        for row in rows
        for btn in row
    )


def filter_url_buttons_only(rows: list[list[ResponseButton]]) -> list[list[ResponseButton]]:
    """Keep only external URL buttons on a farewell message when auto-switching out of the source topic."""
    filtered: list[list[ResponseButton]] = []
    for row in rows:
        url_row = [btn for btn in row if btn.kind == "url"]
        if url_row:
            filtered.append(url_row)
    return filtered
