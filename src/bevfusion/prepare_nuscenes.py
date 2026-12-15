"""Generate BEVFusion info files for nuScenes / nuScenes-mini."""
import argparse
import os
import sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bevfusion-root", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--info-prefix", default=None)
    p.add_argument("--max-sweeps", type=int, default=10)
    a = p.parse_args()

    root = os.path.abspath(a.bevfusion_root)
    data = os.path.abspath(a.data_root)
    if not os.path.isdir(root):
        raise FileNotFoundError(root)
    if not os.path.isdir(data):
        raise FileNotFoundError(data)

    sys.path.insert(0, root)
    from tools.data_converter.nuscenes_converter import create_nuscenes_infos
    prefix = a.info_prefix or os.path.join(data, "nuscenes")
    create_nuscenes_infos(root_path=data, info_prefix=prefix,
                          version=a.version, max_sweeps=a.max_sweeps)
    print("nuScenes info generation completed.")

if __name__ == "__main__":
    main()
