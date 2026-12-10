"""Combine the CPU MACE runner outputs and render the static baseline tables."""
import argparse
from pathlib import Path
import json
import tomllib

MODELS = ("small", "medium", "0b3")
LABEL = {"small": "Small", "medium": "Medium", "0b3": "0b3 Medium"}
REQUESTS = ("E", "EF", "EFV")


def load(path):
    if path.suffix == ".toml":
        return tomllib.loads(path.read_text())
    return json.loads(path.read_text())


def assemble(directory):
    data = {"run": load(directory / "run.json"), "static": [], "profiles": [], "symmetrix": [],
            "torch_ase": load(directory / "torch-ase-medium.json"),
            "pfw_ase_subset": load(directory / "pfw-ase-medium.toml"),
            "graph_build": [load(directory / f"graph-{model}.toml") for model in ("small","medium")]}
    for model in MODELS:
        pfw = load(directory / f"pfw-{model}.toml")
        torch = load(directory / f"torch-{model}.json")
        parity = load(directory / f"parity-{model}.toml")
        assert pfw["metadata"]["checkpoint_sha256"] == torch["metadata"]["checkpoint_sha256"]
        assert pfw["metadata"]["model_id"] == torch["metadata"]["model_id"]
        expected = 9 if model == "medium" else 2
        assert len(parity["results"]) == expected
        assert len(pfw["results"]) == len(torch["results"]) == expected * 6
        keys = lambda r: (r["fixture"], r["request"], r["boundary"])
        index = {keys(row):row for row in torch["results"]}
        for row in pfw["results"]:
            ref = index[keys(row)]
            assert all(row[field] == ref[field] for field in ("fixture_sha256","atoms","edges","cutoff"))
            for entry in (row,ref):
                entry["median_us_per_atom"] = 1e6*entry["median_s"]/entry["atoms"]
            row["torch_over_pfw"] = ref["median_s"]/row["median_s"]
        data["static"].append(dict(name=model,pfw=pfw,torch=torch,parity=parity["results"]))
    repeat = directory / "pfw-repeat-water0500.toml"
    if repeat.exists():
        data["repeat_water0500"] = load(repeat)
    for model in ("small","medium"):
        profile = load(directory / f"profile-{model}.toml")
        for row in profile["results"]:
            for name, stage in row["stages"].items():
                if name in EDGE_STAGES:
                    stage["estimated_ns_per_directed_edge"] = 1e9*stage["estimated_s_per_call"]/row["edges"]
        data["profiles"].append(dict(name=model,**profile))
    for name in ("256-confirmed","8192-confirmed","reference-confirmed","fp64-confirmed","fp64-65536-confirmed","matched"):
        file = directory / f"symmetrix-{name}.json"
        if file.exists():
            data["symmetrix"].append(dict(experiment=name, **load(file)))
    matched = next(entry for entry in data["symmetrix"] if entry["experiment"] == "matched")
    cpu = data["run"]["torch_ase_subset_cpu_affinity"]
    assert matched["metadata"]["cpu_affinity"] == data["torch_ase"]["metadata"]["cpu_affinity"] == cpu
    assert data["pfw_ase_subset"]["metadata"]["cpu_affinity"].endswith(f": {cpu[0]}")
    for key in ("pfw_ase_subset","torch_ase"):
        local = {r["fixture"]:r for r in data[key]["results"]}
        for case in matched["results"]:
            r = local[case["fixture"]]
            assert case["numerical_parity"] and "median_s" in case
            assert all(case[field] == r[field] for field in ("fixture_sha256","atoms","edges","cutoff"))
    return data


EDGE_STAGES = {"edge_basis", "radial_mlp", "message_aggregation", "edge_geometry",
               "message_adjoint", "reverse_radial_mlp_recompute", "reverse_edge_basis",
               "reverse_message_recompute", "reverse_edge_geometry", "radial_mlp_adjoint"}


def table_header(columns):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]


def row(*values):
    return "| " + " | ".join(map(str,values)) + " |"


def render(data):
    lines = ["# CPU MACE baseline measurements", "",
             "See [reproduction and analysis](../../README.md) for run settings and conclusions. "
             "The [machine-readable data](baseline.json) include every sample, min/max spread, "
             "per-atom latency, fixture hashes and software metadata.", "",
             "## Static timings", "",
             "Cells show median seconds in E / EF / EFV order. Sample counts and spread are in the data. "
             "Each boundary is warmed before timing. PFW end-to-end invokes AtomsCalculators, and the Torch forward route "
             "builds its standard MACE graph from ASE and requests the corresponding work. "
             "Stock Torch ASE measurements are listed separately.", ""]
    lines += table_header(("Model","Fixture","Atoms","Directed edges","PFW end-to-end","Torch end-to-end",
                           "PFW prepared","Torch prepared"))
    for entry in data["static"]:
        groups = [{(r["fixture"],r["boundary"],r["request"]):r for r in entry[k]["results"]}
                  for k in ("pfw","torch")]
        for case in entry["parity"]:
            name = case["fixture"]
            values = [" / ".join(f'{index[name,b,q]["median_s"]:.3f}' for q in REQUESTS)
                      for b in ("end_to_end","prepared") for index in groups]
            lines.append(row(LABEL[entry["name"]],name,case["atoms"],case["edges"],*values))
    if "repeat_water0500" in data:
        medium = next(entry for entry in data["static"] if entry["name"] == "medium")
        initial = {(r["request"],r["boundary"]):r["median_s"] for r in medium["pfw"]["results"]
                   if r["fixture"] == "water0500"}
        lines += ["", "### Water0500 timing repeat", "",
                  "The initial PFW run measured EF slower than EFV. The repeat uses the same fixture, "
                  "model, requests and affinity. Both runs are retained.", ""]
        lines += table_header(("Request","Boundary","Initial median (s)","Repeat median (s)"))
        for r in data["repeat_water0500"]["results"]:
            if r["request"] in ("EF","EFV"):
                key = (r["request"],r["boundary"])
                lines.append(row(*key, f"{initial[key]:.3f}", f'{r["median_s"]:.3f}'))
    lines += ["", "## Geometry and parity", "",
              "Each row passed the established milestone tolerances and exact directed image matching. "
              "Parity errors are maxima in eV for energies and virials, and eV/Å for forces.", ""]
    lines += table_header(("Model","Fixture","Volume (Å³)","Mean / p95 / max degree","Energy","Interaction",
                           "Force","Virial","Reference max force"))
    for entry in data["static"]:
        for p in entry["parity"]:
            degrees = " / ".join(f"{p[k]:.2f}" for k in ("mean_degree","p95_degree","max_degree"))
            errors = (f"{p[key]:.2g}" for key in ("energy_error_eV","interaction_error_eV","force_error_eV_A",
                                                   "virial_error_eV","reference_max_force_eV_A"))
            lines.append(row(LABEL[entry["name"]],p["fixture"],f'{p["volume_A3"]:.3f}',degrees,*errors))
    lines += ["", "## Matched public calculator subset", "",
              f'Each row uses logical CPU {data["run"]["torch_ase_subset_cpu_affinity"][0]}. '
              "PFW computes energy, forces and virial. Torch ASE and Symmetrix rebuild their graphs and "
              "compute energy, forces and stress, then convert the stress tensor to virial. "
              "Entries show median (min–max) seconds.", ""]
    lines += table_header(("Fixture","PFW","Torch ASE","Symmetrix ASE"))
    matched = next(entry for entry in data["symmetrix"] if entry["experiment"] == "matched")
    indexes = [{r["fixture"]:r for r in entry["results"]}
               for entry in (data["pfw_ase_subset"],data["torch_ase"],matched)]
    for case in matched["results"]:
        name = case["fixture"]
        values = [f'{r["median_s"]:.3f} ({r["min_s"]:.3f}–{r["max_s"]:.3f})'
                  for r in (index[name] for index in indexes)]
        lines.append(row(name,*values))
    lines += ["", "## Sampled PFW stages", "",
              "Stage time estimates are sampling fractions multiplied by the unprofiled latency of the "
              "same workload. Full per-stage distributions and hardware counters appear in the JSON file.", ""]
    lines += table_header(("Model","Fixture","Request","Unprofiled s/call","Profiled / unprofiled",
                           "Stacks","Largest stage estimates"))
    for p in data["profiles"]:
        for x in p["results"]:
            stages = sorted(x["stages"].items(),key=lambda kv: -kv[1]["samples"])
            top = ", ".join(f'{k} {v["estimated_s_per_call"]*1000:.1f} ms ({v["fraction"]:.1%})'
                            for k,v in stages[:5])
            lines.append(row(LABEL[p["name"]],x["fixture"],x["request"],
                             f'{x["unprofiled_s_per_call"]:.3f}',f'{x["profiled_s"]/x["unprofiled_s"]:.2f}×',
                             x["sampled_stacks"],top))
    lines += ["", "## PFW graph build in isolation", "",
              "Median warmed graph rebuild includes species mapping and uses the same workspace policy.", ""]
    lines += table_header(("Model","Fixture","Median (ms)","Min–max (ms)","Samples"))
    for entry in data["graph_build"]:
        model = entry["metadata"]["model_id"]
        for r in entry["results"]:
            lines.append(row(model,r["fixture"],f'{1e3*r["median_s"]:.3f}',
                             f'{1e3*r["min_s"]:.3f}–{1e3*r["max_s"]:.3f}',r["n"]))
    if data["symmetrix"]:
        lines += ["", "## Symmetrix FP64 parity", "",
                  "Numerical tolerances are the same as the PFW/Torch parity checks. "
                  "Timing rows are restricted to cases that passed parity on the benchmark core.", ""]
        lines += table_header(("Export trial / route / grid","Fixture","Energy error","Interaction error","Force error",
                               "Virial error","Parity","Matched median (s)"))
        for run in data["symmetrix"]:
            for r in run["results"]:
                errors = [f"{r[k]:.2g}" for k in ("energy_error_eV","interaction_error_eV",
                                                   "force_error_eV_A","virial_error_eV")]
                timing = f'{r["median_s"]:.3f}' if run["experiment"] == "matched" else "—"
                route = run["metadata"]["streamed_edges_mode"]
                grid = run["metadata"]["num_spline_points"]
                lines.append(row(f'{run["experiment"]} / {route} / {grid}',r["fixture"],*errors,
                                 "pass" if r["numerical_parity"] else "fail",timing))
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True,exist_ok=True)
    data = assemble(args.run_directory)
    (args.output_directory/"baseline.json").write_text(json.dumps(data,indent=2)+"\n")
    (args.output_directory/"baseline.md").write_text(render(data))


if __name__ == "__main__":
    main()
