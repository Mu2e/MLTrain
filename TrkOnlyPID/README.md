# TrkOnlyPID

## Introduction

TrkOnlyPID is a machine learning algorithm is trained to differentiate between electrons and muons using information only from the tracker.

## Workflow

### Dataset creation
EventNtuple data files are used as input to the training.
The ntuples are skimmed using [make_inputs.py](make_inputs.py) which drops unnecessary data as well as adds branches if any are needed.

Current env recommendation: pyenv rootana 2.5.0

### Model training
The python code provided in the file [TrkOnlyPIDTrain.py](TrkOnlyPIDTrain.py) is used to:
* skim track information from the input ntuples and store the data in local csv files
* define the neural network architecture
* train the algorithm and save the model weights into an ONNX file named "TrkOnlyPID_v{version}.onnx"
* test the algorithm, providing performance metrics
* generate plots to provide more information on the dataset, how the training went, and how the model perform

Current env recommendation: pyenv ana 2.8.0

Once the model is trained and the weights are saved in an ONNX file, this file can be used by TMVA:SOFIE to generate the inference code
that can be used in Offline.
See `scripts/CreateInference.C` to create this model.

Current env recommendation: SimJob MDC2025be musing

## Version history

### v0 (MDC2025 full tracker version)
This version comes from the code before the reduced tracker update (`main` at 8a87cd4a); it can no longer be trained with this script (`--version` accepts only 1).
This version has been trained using MDC2025 datasets:
* signal: nts.mu2e.FlateMinusOnSpill-reco-ntuple.MDC2025-004.root
* background: nts.mu2e.FlatMuMinusOnSpill-reco-ntuple.MDC2025-004.root
It was trained using electrons and muons generated with a flat momentum spectrum from muon stop vertices in the target.
The input features are:
* N(active hits) / N(hits)
* N(null ambiguity hits) / N(active hits)
* p(chi^2) of the track
* straw hit time vs track time at the hit slope

### v1 (MDC2025 reduced tracker version)
The same features as v0 (with the updated calculation of dt/dt, see [ArtAnalysis#17](https://github.com/Mu2e/ArtAnalysis/pull/17)), with the reduced tracker configuration
* signal: nts.mu2e.FlateMinusMix1BB.MDC2025be_best_v2_0.root.files
* background: nts.mu2e.FlatMuMinusMix1BB.MDC2025be_best_v2_0.root.files
