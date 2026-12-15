
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODULES = [
    "src.evidence_fusion.evidence_loader",
    "src.evidence_fusion.reliability_analysis",
    "src.evidence_fusion.temporal_consistency",
    "src.evidence_fusion.uncertainty_analysis",
    "src.evidence_fusion.evidence_fusion",
    "src.evidence_fusion.validate_pipeline",
]

def main():
    print("\n===================================")
    print(" EVI-VLA - STUDENT 3 MASTER PIPELINE")
    print("===================================\n")

    for index, module in enumerate(MODULES, start=1):
        print(f"\n[{index}/{len(MODULES)}] Running {module}")

        result = subprocess.run(
            [sys.executable, "-m", module],
            cwd=PROJECT_ROOT
        )

        if result.returncode != 0:
            print(f"\nPIPELINE FAILED at: {module}")
            sys.exit(result.returncode)

        print(f"Completed: {module}")

    final_file = PROJECT_ROOT / "data/output/final_fused_evidence.json"

    if not final_file.exists():
        print("\nERROR: Final evidence file was not generated.")
        sys.exit(1)

    print("\n===================================")
    print(" ALL SIX MODULES COMPLETED")
    print(" Final output:", final_file)
    print(" PIPELINE STATUS: PASS")
    print("===================================\n")


if __name__ == "__main__":
    main()
