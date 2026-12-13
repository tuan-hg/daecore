{% for kind, definition in definitions.items() %}
{% for area, notes in sections.items() if notes.get(kind) %}
{% if loop.first %}

{{ header_prefix }}# {{ definition.name }}
{% endif %}
{% if loop.length > 1 %}

{{ header_prefix }}## {{ area }}
{% endif %}

{% for note, issues in notes[kind].items() %}
- {{ note.splitlines() | map("trim") | join(" ") }}{{ " (" ~ issues|join(", ") ~ ")" if issues else "" }}
{% endfor %}
{% endfor %}
{% endfor %}
{{ "\n" -}}
