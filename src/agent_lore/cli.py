from __future__ import annotations
import argparse
from dataclasses import replace
import os
import json
import sys
import traceback
from datetime import date, datetime, timezone
from pathlib import Path

from agent_lore.config import load

_last: list[object] = [None]

def _emit(payload: object) -> None:
    _last[0] = payload
    print(json.dumps(payload))

def main(argv: list[str] | None = None, served: bool = False) -> None:
    parser = argparse.ArgumentParser(prog="agent-lore")
    parser.add_argument("--config", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("collect")

    archive_p = sub.add_parser("archive")
    archive_p.add_argument("--week", default=None)

    sub.add_parser("push", help="send this machine's archives to the archive host")
    sub.add_parser("pull", help="archive host: fetch producers' archives over ssh (pull_from)")
    sub.add_parser("inbox", help="archive host: take archives out of the drop-box repo (inbox_repo)")
    sub.add_parser("uncollected", help="list chat histories on this machine that nothing collects")
    sub.add_parser("unpack", help="archive host: unpack other machines' archives for ingest")
    sub.add_parser("ingest")
    sub.add_parser("restore", help="rebuild the file ledger from raw/ and archive/ after losing state/")
    sub.add_parser("usage", help="count model calls (LM Studio, Ollama, Strata, Unsloth): no prompt or reply text is kept")
    sub.add_parser("detect")
    trace_p = sub.add_parser("trace", help="trace each fix commit of a repo to the session that introduced the bug")
    trace_p.add_argument("repo", type=Path)
    trace_p.add_argument("--project", default=None, help="project name in the database (default: the folder name)")
    judge_p = sub.add_parser("judge", help="tier 2: a model judges new flags (needs judge_model in the config)")
    judge_p.add_argument("--limit", type=int, default=None, help="default: judge_max_per_run from the config")
    sub.add_parser("report", help="write this week's report to reports/YYYY-Www.md in the data dir")
    surface_p = sub.add_parser("surface", help="write what was learned as scrubbed Markdown notes plus an index")
    surface_p.add_argument("--out", type=Path, default=None, help="default: <data dir>/surface")
    doctor_p = sub.add_parser("doctor", help="check this machine's setup and when each stage last ran")
    doctor_p.add_argument("--offline", action="store_true", help="skip the ssh and LM Studio checks")

    sub.add_parser("patterns", help="tier 3: group confirmed incidents into patterns (all code)")
    sub.add_parser("merge", help="tier 3: a model folds near-duplicate patterns together and summarizes them")
    propose_p = sub.add_parser("propose", help="tier 3: draft instruction fixes for the top patterns (a model)")
    propose_p.add_argument("--pattern", default=None, help="draft for this pattern id, outside the weekly cap")
    fix_p = sub.add_parser("review", help="accept, reject or defer proposals; accept makes a branch, never main")
    fix_p.add_argument("action", nargs="?", default="list",
                       choices=("list", "show", "accept", "reject", "defer", "sync", "outcomes", "live", "record"))
    fix_p.add_argument("id", nargs="?", default=None)
    fix_p.add_argument("--reason", default="", help="reject: why (kept; the pattern is not proposed again)")
    fix_p.add_argument("--all", action="store_true", help="list: every status, not just pending")
    fix_p.add_argument("--fetch", action="store_true", help="first copy proposals from the archive host")
    fix_p.add_argument("--push", action="store_true", help="accept: also push the branch to origin")
    fix_p.add_argument("--date", default=None, help="live, record: the day the fix went live (YYYY-MM-DD)")
    fix_p.add_argument("--pattern", default=None, help="record: the pattern the fix is for")
    fix_p.add_argument("--title", default=None, help="record: what the fix is")
    fix_p.add_argument("--agents", nargs="+", default=["claude_code"], help="record: agents that load the fix")
    fix_p.add_argument("--scope", default="global", choices=("global", "project"), help="record: where it applies")
    fix_p.add_argument("--repo", default="", help="record, scope project: the project")
    fix_p.add_argument("--reduction", type=int, default=50, help="record: expected drop in the pattern, percent")
    fix_p.add_argument("--note", default="", help="record: why, in a sentence")
    distill_p = sub.add_parser("distill", help="train a local judge on the mixed judge's answers (see distill.py)")
    distill_p.add_argument("step", choices=("export", "label", "dataset"))
    distill_p.add_argument("--windows", type=Path, default=None, help="default: <data dir>/distill/windows.jsonl")
    distill_p.add_argument("--n", type=int, default=2500, help="export: flag windows to sample (plus n/6 controls)")
    distill_p.add_argument("--exclude", type=Path, nargs="*", default=None,
                           help="export: evalsets whose sessions stay out (default: every eval/evalset-*.jsonl)")

    distill_p.add_argument("--allow-hosted", action="store_true",
                           help="required for the label step: windows go to the hosted judge and the Grok CLI")

    sample_p = sub.add_parser("eval-sample")
    sample_p.add_argument("--n", type=int, default=120)
    sample_p.add_argument("--out", type=Path, default=None)

    label_p = sub.add_parser("eval-label")
    label_p.add_argument("--evalset", type=Path, required=True)
    label_p.add_argument("--allow-hosted", action="store_true",
                         help="required: sends every sampled window to OpenRouter and the Grok CLI")

    sweep_p = sub.add_parser("eval-sweep")
    sweep_p.add_argument("--models", nargs="+", required=True)
    sweep_p.add_argument("--evalset", type=Path, required=True)
    sweep_p.add_argument("--labels", type=Path, required=True)
    sweep_p.add_argument("--jev", action="store_true")
    sweep_p.add_argument("--allow-hosted", action="store_true",
                         help="required for any model without the lms: prefix, and for --jev: windows leave this machine")

    review_p = sub.add_parser("eval-review")
    review_p.add_argument("--evalset", type=Path, required=True)
    review_p.add_argument("--labels", type=Path, default=None)
    review_p.add_argument("--out", type=Path, default=None)

    gold_p = sub.add_parser("gold", help="label the human gold set; resumes where you stopped")
    gold_p.add_argument("--evalset", type=Path, default=None, help="default: newest eval/evalset-*.jsonl")
    gold_p.add_argument("--status", action="store_true", help="print progress and exit")

    score_p = sub.add_parser("eval-score")
    score_p.add_argument("--evalset", type=Path, required=True)
    score_p.add_argument("--labels", type=Path, required=True)
    score_p.add_argument("--judges", nargs="*", default=None)

    diary_p = sub.add_parser("diary", help="write the daily diary with a local model (archive host)")
    diary_p.add_argument("--since", type=date.fromisoformat, default=None, help="default: 14 days back")
    diary_p.add_argument("--scheduled", action="store_true", help="do nothing unless diary_enabled is set")
    diary_p.add_argument("--redo", action="store_true", help="rewrite unchanged days too")
    sub.add_parser("index", help="rebuild the search index")
    find_p = sub.add_parser("find", help="find a past session (from a producer: on the archive host)")
    find_p.add_argument("words", nargs="*")
    find_p.add_argument("--show", default=None, metavar="ID", help="print that session's text")
    find_p.add_argument("--since", type=date.fromisoformat, default=None, help="last active on or after YYYY-MM-DD")
    find_p.add_argument("--project", default=None)
    find_p.add_argument("--limit", type=int, default=10)
    day_p = sub.add_parser("day", help="print one day's diary file")
    day_p.add_argument("date")
    sub.add_parser("remote", help="run a find or day sent on standard input (used over ssh)")

    args = parser.parse_args(argv)
    os.umask(0o077)  # everything written here holds conversations; no effect on Windows
    if args.command == "find" and args.since:
        args.since = args.since.isoformat()  # search compares dates as text
    if args.command == "find" and not (args.words or args.show):
        parser.error("find needs words or --show")
    if args.command == "remote":
        from agent_lore import remote
        keep = ["--config", str(args.config)] if args.config else []
        main(keep + remote.parse(sys.stdin.read()), served=True)
        return
    cfg = load(args.config)
    if served:
        cfg = replace(cfg, archive_host="")  # this is the host: answer here

    from agent_lore import runlog
    from agent_lore.scrub import scrub
    if args.command not in runlog.STAGES:
        _dispatch(parser, args, cfg)
        return
    started = datetime.now(timezone.utc)
    try:
        _dispatch(parser, args, cfg)
    except SystemExit as exc:
        runlog.record(cfg, args.command, exc.code in (0, None), _last[0], started)
        raise
    except BaseException as exc:
        runlog.record(cfg, args.command, False, scrub(f"{type(exc).__name__}: {exc}").text[:300], started)
        trace = scrub("".join(traceback.format_exception(exc)))
        if not trace.redactions:
            raise
        sys.stderr.write(trace.text)  # the usual traceback would print the secret into the task's log
        raise SystemExit(1) from None
    # These two carry on past a bad file and exit 0, so the rest of the chain runs; the log still says it failed.
    partial = args.command in ("collect", "ingest") and isinstance(_last[0], dict) and bool(_last[0].get("errors"))
    # One bad answer is retried next run and is not news. Failures with no success at all are.
    done = {"judge": "judged", "diary": "written"}.get(args.command)
    if done and isinstance(_last[0], dict) and _last[0].get("failed") and not _last[0].get(done):
        partial = True
    runlog.record(cfg, args.command, not partial, _last[0], started)

def _search(args: argparse.Namespace, cfg) -> None:
    """find and day print text for a person, locally on the archive host and over ssh from a producer."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(encoding="utf-8")  # a redirected Windows console would otherwise fail on accents
    if cfg.archive_host:
        from agent_lore import remote
        why = remote.why_unavailable(cfg)
        if why:
            print(why)
            sys.exit(1)
        if args.command == "day":
            forward = ["--", args.date]
        else:
            forward = []
            for flag, value in (("--since", args.since), ("--project", args.project), ("--limit", str(args.limit)),
                                ("--show", args.show)):
                if value:
                    # argparse reads a separate "-x" as another option, so attach it.
                    forward += [f"{flag}={value}"] if value.startswith("-") else [flag, value]
            forward += ["--", *args.words]
        code = remote.send(cfg, args.command, forward)
        if code:
            sys.exit(code)
        return
    from agent_lore import search
    from agent_lore.scrub import printable
    if args.command == "day":
        print(printable(search.read_day(cfg, args.date)), end="")
    elif args.show:
        print(printable(search.show(cfg, args.show)))
    else:
        print(printable(search.format_results(
            search.find(cfg, " ".join(args.words), args.since, args.project, args.limit))))


def _day(text: str | None) -> datetime:
    """A --date value (YYYY-MM-DD or a full timestamp) as an aware datetime; none means now."""
    when = datetime.fromisoformat(text) if text else datetime.now(timezone.utc)
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _dispatch(parser: argparse.ArgumentParser, args: argparse.Namespace, cfg) -> None:
    if args.command == "collect":
        from agent_lore.collect import collect
        from agent_lore.sources import SOURCES
        result = collect(cfg, SOURCES, with_context=True)
        _emit({"copied": result.copied, "unchanged": result.unchanged, "context": result.context, "errors": result.errors})
    elif args.command == "archive":
        from agent_lore.archive import archive_week
        path = archive_week(cfg, iso_week=args.week)
        _emit({"path": None if path is None else str(path)})
    elif args.command == "push":
        if cfg.archive_host == "inbox":
            from agent_lore.inbox import send
            result = send(cfg)  # no route to the archive host: go through the drop box
        else:
            from agent_lore.push import push
            result = push(cfg)
        _emit({"sent": result.sent, "unchanged": result.unchanged, "errors": result.errors})
        if result.errors:
            sys.exit(1)
    elif args.command == "pull":
        from agent_lore.pull import pull
        result = pull(cfg)
        _emit({"received": result.received, "unchanged": result.unchanged, "offline": result.offline,
               "errors": result.errors})
        if result.errors:
            sys.exit(1)
    elif args.command == "uncollected":
        from agent_lore.discovery import scan
        _emit(scan())
    elif args.command == "inbox":
        from agent_lore.inbox import receive
        result = receive(cfg)
        _emit(result.as_dict())
        if result.errors:
            sys.exit(1)
    elif args.command == "unpack":
        from agent_lore.unpack import unpack
        result = unpack(cfg)
        _emit({"archives": result.archives, "files": result.files, "older": result.older,
               "unchanged": result.unchanged, "errors": result.errors[:20], "n_errors": len(result.errors)})
        if result.errors:
            sys.exit(1)
    elif args.command == "ingest":
        from agent_lore.ingest import ingest
        _emit(ingest(cfg))
    elif args.command == "restore":
        from agent_lore.restore import restore
        result = restore(cfg)
        _emit(result)
        if result["errors"]:
            sys.exit(1)
    elif args.command == "usage":
        from agent_lore.usage import collect_others, collect_usage
        _emit({"lmstudio": collect_usage(cfg), **collect_others(cfg)})
    elif args.command == "detect":
        from agent_lore.detect import run_rules
        _emit(run_rules(cfg))
    elif args.command == "trace":
        from agent_lore.trace import history_start, summarize, trace
        bugs = trace(cfg, args.repo, args.project)
        out = cfg.data_dir / "reports" / f"trace-{args.project or args.repo.resolve().name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(bugs, indent=1), encoding="utf-8")
        _emit({**summarize(bugs, history_start(cfg)), "report": str(out)})
    elif args.command == "judge":
        from agent_lore.judge.pipeline import run
        _emit(run(cfg, limit=args.limit).as_dict())
    elif args.command == "diary":
        from agent_lore.diary import run
        result = run(cfg, since=args.since, scheduled=args.scheduled, redo=args.redo)
        _emit(result)
        if result.get("unloaded"):
            sys.exit(75)
    elif args.command == "index":
        from agent_lore.search import build_index
        _emit(build_index(cfg))
    elif args.command in ("find", "day"):
        _search(args, cfg)
    elif args.command == "surface":
        from agent_lore.surface import build
        _emit(build(cfg, args.out))
    elif args.command == "patterns":
        from agent_lore.patterns import build
        _emit(build(cfg))
    elif args.command == "merge":
        from agent_lore.merge import run
        _emit(run(cfg))
    elif args.command == "propose":
        from agent_lore.proposals import propose
        result = propose(cfg, pattern_id=args.pattern)
        _emit(result)
        if result["errors"]:
            sys.exit(1)
    elif args.command == "review":
        from agent_lore import review
        if args.fetch:
            print(json.dumps(review.fetch(cfg)))
        if args.action not in ("list", "sync", "outcomes", "record") and not args.id:
            parser.error(f"review {args.action} needs a proposal id")
        if args.action == "sync":
            from agent_lore import outcomes
            _emit(outcomes.sync(cfg))
        elif args.action == "outcomes":
            from agent_lore import outcomes
            results = outcomes.evaluate_all(cfg)
            for r in results:
                print(f"{r['id']}  {r['verdict']:<18} pattern {r['pattern_id']}  live {r['live_at'][:10]}  {r['note']}")
            if not results:
                print("no accepted fix is live yet")
        elif args.action == "live":
            from agent_lore import outcomes
            p = review.get(cfg, args.id)
            _emit({"id": p["id"], "live_at": outcomes.mark_live(cfg, p, _day(args.date))["live_at"]})
        elif args.action == "record":
            if not (args.pattern and args.title and args.date):
                parser.error("review record needs --pattern, --title and --date")
            made = review.record(cfg, args.pattern, args.title, _day(args.date), args.agents, args.scope,
                                 args.reduction, args.note, args.repo)
            _emit({"id": made["id"], "live_at": made["live_at"]})
        elif args.action == "list":
            rows = review.listing(cfg, None if args.all else "pending")
            for row in rows:
                print(f"{row[0]}  {row[1]:<8} {row[2]:>4}x {row[3]:>3} sessions  {row[4]}  — {row[5]}")
            if not rows:
                print("no proposals" + ("" if args.all else " pending"))
        elif args.action == "show":
            print(review.show(cfg, args.id))
        elif args.action == "accept":
            _emit(review.accept(cfg, args.id, push=args.push))
        else:
            _emit(review.decide(cfg, args.id, {"reject": "rejected", "defer": "deferred"}[args.action], args.reason))
    elif args.command == "report":
        from agent_lore.report import write
        _emit({"path": str(write(cfg))})
    elif args.command == "doctor":
        from agent_lore.doctor import as_rows, failed, run
        checks = run(cfg, network=not args.offline)
        for row in as_rows(checks):
            print(f"{row['status']:<5} {row['check']:<18} {row['detail']}")
        if failed(checks):
            sys.exit(1)
    elif args.command == "distill":
        from agent_lore import distill
        windows = args.windows or cfg.data_dir / "distill" / "windows.jsonl"
        if args.step == "export":
            evalsets = args.exclude if args.exclude is not None else sorted((cfg.data_dir / "eval").glob("evalset-*.jsonl"))
            if not evalsets:
                sys.exit("no evalset to exclude: the gold set's sessions must stay out of the training data")
            path = distill.export(cfg, args.n, evalsets, windows)
            _emit({"path": str(path), "windows": len(distill.read_jsonl(path)), "excluded_evalsets": [str(p) for p in evalsets]})
        elif args.step == "label":
            if not args.allow_hosted:
                raise SystemExit("distill label sends windows to hosted services; add --allow-hosted to agree")
            _emit(distill.label(windows, cfg.judge_escalate_at))
        else:
            _emit(distill.dataset(windows, escalate_at=cfg.judge_escalate_at))
    elif args.command == "eval-sample":
        from agent_lore.eval.sample import sample_windows, summarize_evalset
        _emit(summarize_evalset(sample_windows(cfg, n=args.n, out=args.out)))
    elif args.command == "eval-label":
        if not args.allow_hosted:
            raise SystemExit("eval-label sends transcript windows to OpenRouter and the Grok CLI; add --allow-hosted to agree")
        from agent_lore.eval.sample import label_reference, summarize_labels
        _emit(summarize_labels(label_reference(cfg, args.evalset)))
    elif args.command == "eval-sweep":
        if not args.allow_hosted and (args.jev or any(not m.startswith("lms:") for m in args.models)):
            raise SystemExit("models without the lms: prefix and --jev send transcript windows to hosted services; "
                             "add --allow-hosted to agree")
        from agent_lore.eval.sweep import summarize_sweep, sweep
        path = sweep(cfg, args.models, args.evalset, args.labels, jev=args.jev)
        _emit(summarize_sweep(path))
    elif args.command == "eval-review":
        from agent_lore.eval.review import review
        path = review(args.evalset, labels=args.labels, out=args.out)
        rows = 0
        if path.exists():
            rows = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        _emit({"path": str(path), "rows": rows})
    elif args.command == "gold":
        from agent_lore.eval.gold import run_gold
        _emit(run_gold(cfg, evalset=args.evalset, status_only=args.status))
    elif args.command == "eval-score":
        from agent_lore.eval.score import score_cached
        score_cached(args.evalset, args.labels, judges=args.judges)
    else:
        parser.error(f"unknown command {args.command}")

if __name__ == "__main__":
    main(sys.argv[1:])
