"""Panel 9. Create both subtraction tables, then rerun to process selected rows."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for directory in (HERE.parent, HERE / 'codes'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from cli_config import add_options, processing_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from darepy.codes import solvent_subtraction as solvent
    from darepy.codes import incoherent_subtraction as incoherent

    add_options(parser, scans=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--run', action='store_true', help='Run selected rows in both saved tables.')
    modes.add_argument('--background-only', action='store_true', help='Run enabled background steps 3 and 4 only.')
    modes.add_argument('--solvent-only', action='store_true', help='Run reviewed solvent subtraction only; leave incoherent subtraction for later.')
    modes.add_argument('--incoherent-only', action='store_true', help='Run step 4 using per-sample choices of merged or solvent-subtracted input.')
    modes.add_argument('--incoherent-review-only', action='store_true', help='Create/refresh the editable incoherent subtraction CSV without processing.')
    modes.add_argument('--review-only', action='store_true', help='Create both subtraction tables without processing.')
    modes.add_argument('--background-review-only', action='store_true', help='Create/refresh the editable solvent subtraction CSV, without processing curves.')
    parser.add_argument('--apply-background-table', metavar='CSV', help='Import an edited solvent subtraction table.')
    parser.add_argument('--apply-incoherent-table', metavar='CSV', help='Import an edited incoherent subtraction table.')
    args = parser.parse_args(argv)
    solvent_only = args.solvent_only or args.background_review_only
    incoherent_only = args.incoherent_only or args.incoherent_review_only
    if (solvent_only and args.apply_incoherent_table) or (incoherent_only and args.apply_background_table):
        parser.error('The imported table must match the requested stage.')
    config, analysis = processing_config(args)
    if config is None:
        return
    settings = config.get('merging_settings', {})
    stages = []
    if not incoherent_only and (not args.background_only or settings.get('run_step_3_sample_background')):
        stages.append((solvent, args.apply_background_table, settings.get('background_references', []), 'subtract'))
    if not solvent_only and (not args.background_only or settings.get('run_step_4_incoherent')):
        stages.append((incoherent, args.apply_incoherent_table, settings, 'enabled'))
    if not stages:
        print('No subtraction steps enabled in YAML.')
        return

    review = args.review_only or args.background_review_only or args.incoherent_review_only
    explicit = args.run or args.solvent_only or args.incoherent_only or args.background_only
    first = False
    pending = []
    for module, source, defaults, flag in stages:
        path = module.table_path(analysis)
        if review or source or not explicit:
            first |= not path.is_file()
            selection = module.read_table(source) if source else None
            rows = module.discover(analysis, selection, defaults)
            if not rows:
                raise ValueError(f'No merged samples in {analysis}. Run Panel 8 first.')
            module.save_table(analysis, rows)
        else:
            if not path.is_file():
                raise ValueError(f'Missing {path}. Create it with --review-only first.')
            rows = module.read_table(path)
        print('Review table:', path)
        if solvent_only or incoherent_only or any(row[flag] for row in rows):
            pending.append((module, rows))
    if review or (first and not explicit):
        print('Edit the CSV selections and rerun to subtract.')
        return
    if not pending:
        print('No rows selected. Set subtract or enabled to true in the appropriate CSV.')
        return
    # Finish solvent processing before any fits using its outputs.
    for module, rows in pending:
        module.run(analysis, rows)


# %% Run or debug this file in Spyder
if __name__ == '__main__':
    main()
