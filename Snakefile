K_VALUES = list(range(1, 6))

WORK_DIR = "lc_work"
NMD = config.get("nmd") or (lambda: (_ for _ in ()).throw(ValueError(
    "NMD path required. Run: snakemake --config nmd=/path/to/nmd.tif"
)))()

CLASSIFIER = config.get("classifier", "knn")
if CLASSIFIER == "knn":
    VARIANTS = [f"knn_k{k}" for k in K_VALUES]
elif CLASSIFIER == "rf":
    VARIANTS = ["rf"]
else:
    raise ValueError(f"Unknown classifier '{CLASSIFIER}'. Choose 'knn' or 'rf'.")


rule all:
    input:
        expand("landcover_{variant}.tif", variant=VARIANTS),
        expand("result_{variant}.png", variant=VARIANTS),


rule preprocess:
    input:
        nmd=NMD,
    output:
        samples=WORK_DIR + "/samples.npz",
        geo="samples.gpkg",
    shell:
        "python lc_preprocess.py --nmd {input.nmd} --output {output.samples} --samples-geo {output.geo}"


rule inference_knn:
    input:
        samples=WORK_DIR + "/samples.npz",
    output:
        predictions=WORK_DIR + "/predictions_knn_k{k}.npz",
    shell:
        "python lc_inference_knn.py --samples {input.samples} --output {output.predictions} --k {wildcards.k}"


rule inference_rf:
    input:
        samples=WORK_DIR + "/samples.npz",
    output:
        predictions=WORK_DIR + "/predictions_rf.npz",
    shell:
        "python lc_inference_rf.py --samples {input.samples} --output {output.predictions}"


rule export:
    input:
        samples=WORK_DIR + "/samples.npz",
        predictions=WORK_DIR + "/predictions_{variant}.npz",
    output:
        tif="landcover_{variant}.tif",
    shell:
        "python lc_export.py --samples {input.samples} --predictions {input.predictions} --output {output.tif}"


rule confusion_matrix:
    input:
        reference=NMD,
        experiment="landcover_{variant}.tif",
    output:
        plot="result_{variant}.png",
    shell:
        "python confusion_matrix.py --reference {input.reference} --experiment {input.experiment} --title '{wildcards.variant}' --output {output.plot}"
