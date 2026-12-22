# Failed Cases Report

Total: 7  |  Accepted: 1  |  Failed: 6

## blank_scan.png
- blank image: almost no intensity variation

## blurred_scan.png
- blurred: sharpness (Laplacian variance) 1.119 < 20.0

## corrupted_scan.png
- Could not decode image (file may be corrupted): sample_data/corrupted_scan.png

## dark_scan.png
- too dark (underexposed): mean intensity 9.091 < 20.0

## overexposed_scan.png
- overexposed: mean intensity 246.166 > 235.0

## wrong_size_scan.png
- wrong size: expected 256x256, got 64x64
