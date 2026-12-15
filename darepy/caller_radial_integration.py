# -*- coding: utf-8 -*-
"""
DarePy-SANS: Main Orchestration Script (Integration Only)
Fixed: Loads previous results and maps transmission distance correctly.
"""
import sys
import time
import os
import pickle
import subprocess


# 1. Get the directory of the current script (darepy/codes/)
current_script_dir = os.path.dirname(os.path.abspath(__file__))
# 2. Go up one level to find utils.py (in darepy/)
parent_dir = os.path.dirname(current_script_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# 2. Point directly to the 'codes' subdirectory where utils.py and backends live
codes_dir = os.path.join(parent_dir, "darepy/codes")

if codes_dir not in sys.path:
    sys.path.insert(0, codes_dir)


# ==========================================
# STEP 0 & 1: LOAD MASTER CONFIGURATIONS
# ==========================================
from utils import load_config, load_instrument_registry, create_analysis_folder, save_results
import prepare_input as org
import integration as ri

ext_cfg = load_config()
from darepy.codes.integration_math import settings as integration_settings
integration_options=integration_settings(ext_cfg.get('analysis_flags',{}))
INSTRUMENT_REGISTRY = load_instrument_registry()
sample_environment = ext_cfg.get('sample_environment', {})
selected_inst = ext_cfg['instrument_setup']['which_instrument']


# ==========================================
# STEP 2: CONSTRUCT CONFIGURATION OBJECT
# ==========================================
configuration = {
    'instrument': INSTRUMENT_REGISTRY[selected_inst],
    'experiment': {
        'calibration': ext_cfg['calibration_samples'],
        'wl_input': ext_cfg['pipeline_control']['wavelength'],
        'sample_thickness': ext_cfg.get('calibration_samples', {}).get('thickness', {}),
        'beamstop': ext_cfg.get('transmission_setup', {}).get('beamstop', 'semitransparent'),
        'trans_dist': ext_cfg.get('transmission_setup', {}).get('dist_trans_measurements', 18),
        'sample_environment': sample_environment,
        'resolution_settings': ext_cfg['resolution_settings']
    },
    'physics_corrections': ext_cfg.get('physics_corrections', {}),
    'analysis': {
        'path_dir': ext_cfg['analysis_paths']['project_base'],
        'path_hdf_raw': ext_cfg['analysis_paths']['raw_data'],
        'scripts_dir': ext_cfg['analysis_paths']['scripts_dir'],
        'add_id': ext_cfg['analysis_flags'].get('add_id', ''),
        'exclude_files': ext_cfg['pipeline_control'].get('exclude_files', []),
        'force_reintegrate': ext_cfg['pipeline_control']['force_reintegrate'],
        'add_plot_azimuthal': ext_cfg['analysis_flags']['add_plot_azimuthal'],
        'save_plot_radial': ext_cfg['analysis_flags']['save_plot_radial'],
        'save_integration_review_data': ext_cfg['analysis_flags'].get('save_integration_review_data',True),
        'save_data_azimuthal': ext_cfg['analysis_flags']['save_data_azimuthal'],
        'save_2d_patterns': ext_cfg['analysis_flags']['save_2d_patterns'],
        'save_format_2d': integration_options['save_format_2d'],
        'sectors_nr': integration_options['sectors_nr'],
        'integration_spacing': integration_options['integration_spacing'],
        'beam_center_guess': {
            # Beam centers MUST be floats for sub-pixel accuracy in pyFAI
            k: [float(x) for x in str(v).split(',')] if isinstance(v, str) else v
            for k, v in ext_cfg['detector_geometry']['beam_center_guess'].items()
        },
        # Shared region builder supports legacy boxes and explicit shape records.
        'beamstopper_coordinates': ext_cfg['detector_geometry']['beamstopper_coordinates'],
        'transmission_coordinates': ext_cfg['detector_geometry'].get('transmission_coordinates', {}),
        'target_detector_distances': ext_cfg['pipeline_control']['target_detector_distances']
    }
}

# Resolve target folder and extract toggle configuration
analysis_folder = create_analysis_folder(configuration)
apply_transmission = configuration['physics_corrections'].get('apply_transmission', False)
result_file = os.path.join(analysis_folder, 'result.npy')

def load_workspace():
    if not os.path.isfile(result_file):
        return {}
    with open(result_file, 'rb') as stream:
        return pickle.load(stream)


def has_transmissions(workspace):
    inventory = workspace.get('overview', {}).get('all_files', {})
    names = inventory.get('name_hdf', [])
    return len(names) > 0 and len(inventory.get('transmission', [])) == len(names)


result = load_workspace()
if apply_transmission:
    if not has_transmissions(result):
        if not ext_cfg.get('pipeline_control', {}).get('run_transmission', True):
            sys.exit('No saved transmission values. Disable Apply Transmission for uncorrected '
                     'integration or enable transmission calculation.')
        print('Calculating requested transmission corrections...')
        cmd = [sys.executable, os.path.join(current_script_dir, 'caller_transmission.py')]
        if len(sys.argv) > 1 and sys.argv[1].lower().endswith(('.yaml', '.yml')):
            cmd.append(os.path.abspath(sys.argv[1]))
        subprocess.run(cmd, check=True)
        result = load_workspace()
        if not has_transmissions(result):
            sys.exit('Transmission calculation produced no transmission column. Check Panel 5 '
                     'or disable Apply Transmission for uncorrected integration.')
else:
    # Index scattering files directly, even after an earlier listing or transmission run.
    # Keep previous corrections available for a later corrected run on the same scans.
    print('Apply Transmission is off. Indexing raw scans without transmission correction.')
    overview = result.setdefault('overview', {})
    previous = overview.get('all_files', {})
    current = org.list_files(configuration, result, persist=False)
    if not current.get('name_hdf'):
        sys.exit('No included HDF files found for radial integration.')
    if ('transmission' in previous and all(current.get(k) == previous.get(k)
            for k in ('name_hdf', 'sample_name', 'detx_m', 'wl_A'))):
        current['transmission'] = previous['transmission']

# STEP 4: EXECUTION PIPELINE
# ==========================================
ctrl = ext_cfg.get('pipeline_control', {})
# Always use current settings, including when result.npy was created by an
# earlier run or transmission calculation.
result.setdefault('integration',{}).update(
    integration_points=integration_options['integration_points'],
    pixel_range_azim=integration_options['pixel_range_azim'],
    sectors_nr=integration_options['sectors_nr'],
    integration_spacing=integration_options['integration_spacing'])
iteration = 1

while True:
    pipeline_start_time = time.time()
    print("\n" + "="*50)
    print(f"   STARTING RADIAL INTEGRATION (Iteration {iteration})")
    print("="*50)


    # 2. Integration Loop
    if ctrl.get('run_reduction', True):
        result = org.select_detector_distances(configuration, result)
        target_dist = configuration['analysis']['target_detector_distances']

        if target_dist == 'all' or target_dist == '':
            processed_det_distances = [
                k.replace('det_files_', '') for k in result['overview'].keys() if k.startswith('det_files_')
            ]
        elif isinstance(target_dist, int) or isinstance(target_dist, float):
            target_str = str(float(target_dist)).replace('.', 'p')
            processed_det_distances = [k.replace('det_files_', '') for k in result['overview'].keys()
                                       if k.startswith('det_files_') and k.endswith(target_str)]
        else:
            target_strings = [str(float(d)) for d in target_dist]
            processed_det_distances = [
                k.replace('det_files_', '') for k in result['overview'].keys()
                if k.startswith('det_files_') and str(float(k.replace('det_files_', '').replace('p', '.'))) in target_strings
            ]

        for det_str in processed_det_distances:
            print(f" -> Processing Distance: {det_str.replace('p', '.')}m")
            result = ri.set_integration(configuration, result, det_str)

    # --- STEP 5: PERSIST RESULTS FOR RADIAL INTEGRATION ---
    analysis_folder = create_analysis_folder(configuration)
    save_results(analysis_folder, result)

    elapsed_time = time.time() - pipeline_start_time
    print(f"\nIteration {iteration} finished in {elapsed_time:.2f} seconds.")

    if not ext_cfg.get('pipeline_control', {}).get('live_monitoring', False):
        break
    time.sleep(ext_cfg.get('pipeline_control', {}).get('monitor_interval', 60))
    iteration += 1

print("\nPipeline Complete.")
