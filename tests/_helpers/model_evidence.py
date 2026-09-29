"""Small, hand-checkable records for offline publication checks."""


def classifier_record():
    facets = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')
    return {
        'model_order': ['a', 'b'],
        'models': {'a': {'id': 'example/a'}, 'b': {'id': 'example/b'}},
        'rows': [
            {
                'id': f'p{i + 1}', 'group': 'g1',
                'labels': {facet: label for facet in facets},
                'scores': {model: {facet: score for facet in facets} for model in ('a', 'b')},
            }
            for i, (label, score) in enumerate(((1, 0.9), (0, 0.1), (None, 0.5)))
        ],
    }
