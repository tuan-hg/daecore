"""The declared title and lead options shared by text readers."""


def reader_metadata(fields, options, stem, sections):
    def field(option, default=None):
        key = options.get(option, default)
        return fields.get(key) if isinstance(key, str) else None

    title = field('title_field', 'title')
    if not title and options.get('doc_title_from_first_h1', True):
        title = next((s.title for s in sections if s.level == 1 and s.title), None)
    if not title and options.get('title_from_filename', True):
        title = stem
    description = field('lead_field')
    lead = f'{title} — {description}' if title and description and title != description else title or description
    return title, lead
