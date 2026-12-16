{% set shown = namespace(heading="") %}
{% for notes in sections.values() %}
{% for kind, definition in definitions.items() if notes.get(kind) %}
{% if definition.name != shown.heading %}
{% set shown.heading = definition.name %}

{{ header_prefix }}# {{ definition.name }}

{% endif %}
{% for note, issues in notes[kind].items() %}
- {{ "(" ~ kind ~ ") " if kind in ("breaking", "security") }}{{ note.splitlines() | map("trim") | join(" ") }}{{ " (" ~ issues|join(", ") ~ ")" if issues else "" }}
{% endfor %}
{% endfor %}
{% endfor %}
{{ "\n" -}}
