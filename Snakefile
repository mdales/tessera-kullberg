K_VALUES = list(range(1, 6))

WORK_DIR = "lc_work"
NMD = config.get("nmd") or (lambda: (_ for _ in ()).throw(ValueError(
    "NMD path required. Run: snakemake --config nmd=/path/to/nmd.tif"
)))()


rule all:
    input:
        expand("landcover_k{k}.tif", k=K_VALUES),
        expand("result_k{k}.png", k=K_VALUES),


rule preprocess:
    input:
        nmd=NMD,
    output:
        samples=WORK_DIR + "/samples.npz",
        geo="samples.gpkg",
    shell:
        "python lc_preprocess.py --nmd {input.nmd} --output {output.samples} --samples-geo {output.geo}"


rule inference:
    input:
        samples=WORK_DIR + "/samples.npz",
    output:
        predictions=WORK_DIR + "/predictions_k{k}.npz",
    shell:
        "python lc_inference.py --samples {input.samples} --output {output.predictions} --k {wildcards.k}"


rule export:
    input:
        samples=WORK_DIR + "/samples.npz",
        predictions=WORK_DIR + "/predictions_k{k}.npz",
    output:
        tif="landcover_k{k}.tif",
    shell:
        "python lc_export.py --samples {input.samples} --predictions {input.predictions} --output {output.tif}"


rule confusion_matrix:
    input:
        reference=NMD,
        experiment="landcover_k{k}.tif",
    output:
        plot="result_k{k}.png",
    shell:
        "python confusion_matrix.py --reference {input.reference} --experiment {input.experiment} --title 'k={wildcards.k}' --output {output.plot}"
