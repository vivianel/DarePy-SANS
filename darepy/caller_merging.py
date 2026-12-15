"""Panel 8. Create a merging table, then rerun to merge reviewed curves."""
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
    from utils import parse_scan_list
    from merging_review import load_for_merging
    from metadata_html import parse_exclusion_selection

    add_options(parser)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--review-only', action='store_true', help='Refresh CSV and HTML without merging.')
    modes.add_argument('--merging-only', '--run', action='store_true', help='Merge the saved selection.')
    parser.add_argument('--refresh-table', action='store_true', help='Accept removal of missing files.')
    parser.add_argument('--apply-table', metavar='CSV', help='Import an edited merging CSV.')
    args = parser.parse_args(argv)
    ext_cfg, path_dir_an = processing_config(args)
    if ext_cfg is None:
        return
    m_set = ext_cfg.get('merging_settings', {})
    if not args.merging_only or args.refresh_table or args.apply_table or args.include_scans or args.exclude_scans:
        from merging_review import refresh_table, table_path
        first = not table_path(path_dir_an).is_file()
        refresh_table(path_dir_an,
                      excluded=parse_scan_list(ext_cfg.get('pipeline_control', {}).get('exclude_files', [])),
                      source=args.apply_table,
                      include_scans=parse_exclusion_selection(args.include_scans),
                      exclude_scans=parse_exclusion_selection(args.exclude_scans),
                      allow_missing=args.refresh_table)
        if args.review_only or (first and not args.merging_only):
            print('Review the CSV and rerun to merge.')
            return

    raw_skip_start = m_set.get('skip_start', {})
    raw_skip_end = m_set.get('skip_end', {})

    # This gracefully handles if the YAML provided '1.6' (str), 1.6 (float), or 6 (int)
    automatic_overlap = bool(m_set.get('automatic_overlap', True))
    skip_start = {} if automatic_overlap else {float(k): int(v) for k, v in raw_skip_start.items()}
    skip_end = {} if automatic_overlap else {float(k): int(v) for k, v in raw_skip_end.items()}

    if args.merging_only or m_set.get('run_step_2_merging', True):
        merged_files = load_for_merging(
            path_dir_an,
            excluded=parse_scan_list(ext_cfg.get('pipeline_control', {}).get('exclude_files', [])),
            require_table=True)
        if not merged_files:
            raise ValueError('No measurements are selected for merging. Review the merging table first.')
        import post_processing as pp
        pp.merging_data(path_dir_an, merged_files, skip_start, skip_end,
                        common_q_export=bool(m_set.get('common_q_export', True)),
                        correct_detector_background=bool(m_set.get('correct_detector_background', True)),
                        automatic_overlap=automatic_overlap,
                        save_figures=bool(m_set.get('save_merged_figures', False)))
    else:
        print('Merging step 2 is disabled. Use --run to merge explicitly.')


# %% Run or debug this file in Spyder
if __name__ == '__main__':
    main()
