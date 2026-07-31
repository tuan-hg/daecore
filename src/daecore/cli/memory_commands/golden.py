"""Golden-set evaluation, capture, bootstrap, baseline, and training export."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore import envconf, term
from daecore.cli import data, exit_codes
from daecore.cli.memory_commands.common import (
    _load_context_bundle,
    _load_golden_cases,
    _render_atomic_write_interrupt,
    _write_explicit_output,
)
from daecore.cli.retrieval_commands import _query_variant_pairs


def cmd_memory_eval(args):
    """Evaluate generated-memory retrieval against a JSONL golden set."""
    import daecore.cli.memory_commands as _pkg
    from daecore.eval.memory import evaluate_memory_cases, load_memory_golden_set

    cases, input_code = _load_golden_cases(Path(args.golden), load_memory_golden_set)
    if cases is None:
        return input_code
    context_only = [
        case.get('id') or case.get('query')
        for case in cases
        if not (
            case.get('expected_ids')
            or case.get('expected_contains')
            or case.get('forbidden_ids')
            or case.get('forbidden_contains')
        )
    ]
    if context_only:
        term.step(
            'fail', 'context-composition cases are not supported',
            detail=', '.join(map(str, context_only)), stream=sys.stderr,
        )
        term.fix_hint('daecore memory eval-context', stream=sys.stderr)
        return exit_codes.FAILED
    gates = {
        'min_recall_at_k': args.min_recall_at_k,
        'max_forbidden_hit_rate': args.max_forbidden_hit_rate,
        'max_stale_hit_rate': args.max_stale_hit_rate,
        'max_overload_hit_rate': args.max_overload_hit_rate,
        'max_candidate_hit_rate': args.max_candidate_hit_rate,
    }
    result = evaluate_memory_cases(_pkg._memory_store(args), cases, gates=gates)
    data.emit_json(result)
    return exit_codes.OK if result.get('passed') else exit_codes.FAILED


def cmd_memory_eval_context(args):
    """Evaluate saved brief JSON bundles against context cases."""
    from daecore.eval.context import evaluate_context_bundle_cases
    from daecore.eval.memory import load_memory_golden_set

    cases, input_code = _load_golden_cases(Path(args.golden), load_memory_golden_set)
    if cases is None:
        return input_code
    payload, input_code = _load_context_bundle(Path(args.bundle))
    if payload is None:
        return input_code
    if isinstance(payload, dict) and 'sections' in payload:
        case_id = args.case_id or (cases[0]['id'] if cases else payload.get('query'))
        bundles: dict[str, dict] | list[dict] = {str(case_id): payload}
    elif isinstance(payload, dict) and 'bundles' in payload:
        bundles = payload['bundles']
    elif isinstance(payload, list):
        bundles = payload
    else:
        bundles = payload
    result = evaluate_context_bundle_cases(cases, bundles)
    data.emit_json(result)
    return exit_codes.OK if result.get('passed') else exit_codes.FAILED


def cmd_memory_capture_context(args):
    """Capture live brief-equivalent bundles for context eval."""
    import daecore.cli.memory_commands as _pkg
    from daecore import storage
    from daecore.eval.context import capture_context_bundles_for_cases
    from daecore.eval.memory import load_memory_golden_set
    from daecore.retrieval import capture_context_source_results
    from daecore.retrieval.indexer import (
        _index_is_stale,
        build_index,
        make_embedder,
        query_path_providers,
    )
    from daecore.retrieval.searcher import SemanticSearcher
    from daecore.storage.index_generations import index_exists

    config = _pkg._load_config(args)
    if not index_exists(config.index_path):
        term.precondition('no index', 'refresh', stream=sys.stderr)
        return exit_codes.FAILED
    if _index_is_stale(config):
        if bool(envconf.get('DAECORE_AUTO_REFRESH_ON_STALE')):
            term.step(
                'info', 'index is stale; auto-refreshing',
                detail='DAECORE_AUTO_REFRESH_ON_STALE=1', stream=sys.stderr,
            )
            from daecore.inference.residency import ResidencyEscalationRequired

            try:
                build_index(config)
            except ResidencyEscalationRequired as exc:
                from daecore.cli.retrieval_commands import (
                    _refuse_live_residency_escalation,
                )

                return _refuse_live_residency_escalation(exc)
        else:
            term.step(
                'warn', 'index is stale',
                detail='captured context metrics may not reflect current sources',
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh', stream=sys.stderr)
    cases, input_code = _load_golden_cases(Path(args.golden), load_memory_golden_set)
    if cases is None:
        return input_code
    try:
        searcher = SemanticSearcher(
            str(config.index_path),
            embedder_model=config.embedder_model,
            reranker_model=config.reranker_model,
        )
    except storage.SchemaMismatchError as e:
        term.step('warn', 'index schema mismatch', detail=str(e), stream=sys.stderr)
        term.fix_hint('daecore refresh', stream=sys.stderr)
        return exit_codes.DRIFT
    try:
        model = make_embedder(
            providers=query_path_providers(),
            model_id=config.embedder_model,
        )

        def corpus_retriever(query: str):
            q_emb = list(model.embed([storage.EMBED_QUERY_PREFIX + query]))[0]
            query_variants = _query_variant_pairs(model, query, q_emb)
            results: list[dict] = []
            for source in config.sources:
                results.extend(capture_context_source_results(
                    searcher,
                    config,
                    source,
                    query,
                    q_emb,
                    max_per_source=args.max_per_source,
                    threshold=args.threshold,
                    query_variants=query_variants,
                ))
            return results

        def memory_query_embedder(query: str):
            return list(model.embed([storage.EMBED_QUERY_PREFIX + query]))[0]

        payload = capture_context_bundles_for_cases(
            cases,
            corpus_retriever=corpus_retriever,
            memory_store=_pkg._memory_store(args, config),
            max_corpus=args.max_per_source * max(1, len(config.sources)),
            max_memory=args.max_memory,
            include_candidates=args.include_candidates,
            memory_searcher=searcher,
            memory_query_embedder=memory_query_embedder,
        )
    finally:
        searcher.close()
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output_code = _write_explicit_output(output, text, verb='capture-context')
        if output_code != exit_codes.OK:
            return output_code
    else:
        data.emit(text, end='')
    return exit_codes.OK


def cmd_memory_bootstrap_golden(args):
    """Derive a starter generated-memory golden set from the local memory store."""
    import daecore.cli.memory_commands as _pkg
    from daecore.eval.memory import build_memory_golden_cases

    config = _pkg._load_config(args)
    output = Path(args.output) if args.output else config.repo_root / 'eval' / 'memory_golden.jsonl'
    cases = build_memory_golden_cases(_pkg._memory_store(args), target_per_type=args.target_per_type)
    if not cases:
        term.precondition('no generated-memory records', 'remember', stream=sys.stderr)
        return exit_codes.FAILED
    text = ''.join(json.dumps(case, sort_keys=True) + '\n' for case in cases)
    try:
        data.write_text_atomic(output, text, overwrite=args.force)
    except data.AtomicWriteInterrupted as exc:
        return _render_atomic_write_interrupt(exc, output, noun='golden set')
    except KeyboardInterrupt:
        term.aborted(
            f'golden set write interrupted at {output}; publication state unknown',
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {output} before retrying', stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except FileExistsError as e:
        term.step('fail', 'golden set already exists', detail=str(e), stream=sys.stderr)
        term.fix_hint(
            f'daecore memory bootstrap-golden --output {output} --force',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    except data.AtomicPublishBusyError as exc:
        term.step(
            'fail', 'golden set publication busy', detail=str(exc),
            stream=sys.stderr,
        )
        force_flag = ' --force' if args.force else ''
        term.fix_hint(
            f'daecore memory bootstrap-golden --output {output}{force_flag}',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    except data.AtomicPublishCleanupError as exc:
        term.step(
            'fail', 'golden set published but temporary-file cleanup failed',
            detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint(f'inspect {output} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except data.DirectorySyncError as exc:
        term.step(
            'fail', 'golden set published but directory sync failed', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(f'inspect {output} before retrying', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        term.step(
            'fail', 'golden set could not be written', detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore memory bootstrap-golden --help', stream=sys.stderr)
        return exit_codes.FAILED
    if args.format == 'json':
        data.emit_json({'output': str(output), 'case_count': len(cases), 'cases': cases})
    else:
        term.header('daecore memory bootstrap-golden', stream=sys.stdout)
        term.summary(f'wrote {len(cases)} case(s) to {output}', stream=sys.stdout)
    return exit_codes.OK


def cmd_memory_baseline(args):
    """Run and optionally save a generated-memory pre-training baseline report."""
    import daecore.cli.memory_commands as _pkg
    from daecore.eval.memory import build_memory_eval_baseline, load_memory_golden_set

    golden_path = Path(args.golden)
    cases, input_code = _load_golden_cases(golden_path, load_memory_golden_set)
    if cases is None:
        return input_code
    gates = {
        'min_recall_at_k': args.min_recall_at_k,
        'max_forbidden_hit_rate': args.max_forbidden_hit_rate,
        'max_stale_hit_rate': args.max_stale_hit_rate,
        'max_overload_hit_rate': args.max_overload_hit_rate,
        'max_candidate_hit_rate': args.max_candidate_hit_rate,
    }
    baseline = build_memory_eval_baseline(
        _pkg._memory_store(args),
        cases,
        golden_path=golden_path,
        gates=gates,
        min_training_examples=args.min_training_examples,
    )
    text = json.dumps(baseline, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output_code = _write_explicit_output(output, text, verb='baseline')
        if output_code != exit_codes.OK:
            return output_code
    else:
        data.emit(text, end='')
    return exit_codes.FAILED if args.strict and not baseline['eval']['passed'] else exit_codes.OK


def cmd_memory_export_training(args):
    """Export memory lifecycle signals for later retriever/reranker tuning."""
    import daecore.cli.memory_commands as _pkg
    from daecore.memory import build_training_dataset, build_training_examples

    store = _pkg._memory_store(args)
    if args.dataset:
        dataset = build_training_dataset(
            store,
            split_seed=args.split_seed,
            validation_fraction=args.validation_fraction,
            holdout_fraction=args.holdout_fraction,
        )
        text = json.dumps(dataset, indent=2, sort_keys=True) + '\n'
    else:
        examples = build_training_examples(store)
        text = ''.join(json.dumps(example, sort_keys=True) + '\n' for example in examples)
    if args.output:
        output = Path(args.output)
        output_code = _write_explicit_output(output, text, verb='export-training')
        if output_code != exit_codes.OK:
            return output_code
    else:
        data.emit(text, end='')
    return exit_codes.OK
