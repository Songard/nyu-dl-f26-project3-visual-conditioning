# Saved observations

Each clip has an observed frame 0 followed by scored frames 1 through 32. Clip identifiers are short scene labels. All images are selected panels from the saved output, not newly generated examples. The analysis uses each pair once, irrespective of how many frames were saved for display.

## Conditioning

`conditioning.csv` and `earlier.csv` contain full-precision scores from the same eight runs per checkpoint: four clips times two rendering settings. There are four distinct clips, not eight. The baseline keeps the branch, reference photos, history, text and initial noise but clears the 16 rendering channels for target and history. A constant white input and padding are retained.

Scoring used decoded floating-point predictions clipped to [0,255] before display quantization. The RGB means and raw MSE use the same predictions and mask. The original evaluation pooled squared errors over valid RGB values in all 32 future frames, then used 10 log10(255 squared / MSE). It averaged AlexNet LPIPS across those frames. For Walk 1 and Walk 2 the same spatial mask was used throughout each clip; invalid pixels were omitted from MSE and blacked out on both sides for LPIPS. The hallway and parking lot used colored point clouds. The two walks used reconstructed street views. All four available matched pairs were included. The source records do not certify disjoint locations or a complete audit of target-image reuse in all reconstructions.

`rgb_means.csv` contains the recorded and predicted RGB means for each scored frame and condition at 4,000 updates. Pixel counts per frame are constant within a clip. Subtracting mean squared channel bias from the raw MSE gives the centered MSE without clipping or rounding shifted pixels. The centered score measures spatial variations in color as well as layout.

## Layer probes

`blocks.csv` describes the five saved sampling states, noise levels and four settings per state. Its PSNR and LPIPS are archived **clip** measurements. Table 5 instead computes a spatial error directly from the **frame 32** PNGs. The model first follows its normal trajectory. At selected noisy states it predicts a clean clip with different groups of branch outputs suppressed, without feeding those alternatives into later steps. The step number counts sampling iterations, whereas the frame number identifies a time in the video. The saved trajectory for this probe used BF16 states and formed the instantaneous clean prediction in FP32. The separate adapter experiment accumulated Euler updates in FP32. Thus the step 60 all-on probe (15.645 dB) and the starting Park video for adaptation (15.728 dB) are different records, not a common baseline. Compare only within a row of each experiment. The first four additions occur after blocks 1, 6, 11 and 16; the last four follow blocks 21, 26, 31 and 36.

## Adaptation

`adaptation.csv` records a common start and two arms at 32, 128 and 256 additional updates. The original training logs matched all 2,048 sample identities and random noise draws between arms, using a fresh optimizer in each. The arms continue to train their own branches and gates. One also trains LoRA. Park and Street are two different clips from the four input-test clips. Roof is diagnostic only: its proxy reconstruction used target photos. Including that case changes the 256-update mean LPIPS difference from -0.00560 to -0.01144. Only one random draw per clip is available for inference.

## Image key

- `probe_truth` and `step*`: full 832 by 480 RGB images for the spatial analysis. Each is the last video frame, evaluated at one specific sampling step.
