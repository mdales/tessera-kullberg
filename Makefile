OUTPUT   ?= landcover.tif
WORK_DIR ?= lc_work

SAMPLES     := $(WORK_DIR)/lc_samples.npz
PREDICTIONS := $(WORK_DIR)/lc_predictions.npz

.PHONY: all clean

all: $(OUTPUT)

$(WORK_DIR):
	mkdir -p $@

$(SAMPLES): | $(WORK_DIR)
	@[ -n "$(NMD)" ] || (echo "Error: NMD is required. Run: make NMD=/path/to/nmd.tif"; exit 1)
	python lc_preprocess.py --nmd "$(NMD)" --output "$@"  --samples-geo samples.gpkg

$(PREDICTIONS): $(SAMPLES)
	python lc_inference.py --samples "$<" --output "$@"

$(OUTPUT): $(PREDICTIONS) $(SAMPLES)
	python lc_export.py --samples "$(SAMPLES)" --predictions "$(PREDICTIONS)" --output "$@"

clean:
	rm -rf $(WORK_DIR) $(OUTPUT)
