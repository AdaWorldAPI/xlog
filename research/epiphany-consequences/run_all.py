"""Reproduce all EPIPHANY research results into results/*.json and summary."""
import json
import pathlib

import amendment_soa
import codec_carriers
import consumers
import multiplicity_cases
import presence_continuation
import synthesis
import numerical_admission
import keep_fold
import sufficiency

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)

MODULES = {
    "presence_continuation": presence_continuation,
    "multiplicity_cases": multiplicity_cases,
    "codec_carriers": codec_carriers,
    "amendment_soa": amendment_soa,
    "consumers": consumers,
    "synthesis": synthesis,
    "numerical_admission": numerical_admission,
    "keep_fold": keep_fold,
    "sufficiency": sufficiency,
}

def main():
    summary = {}
    for name, mod in MODULES.items():
        out = mod.run()
        (RES / f"{name}.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
        summary[name] = "ok"
    (RES / "run_status.json").write_text(json.dumps({"status": summary, "all_modules_completed": True}, indent=2) + "\n")
    print("all modules completed:", ", ".join(summary))

if __name__ == "__main__":
    main()
