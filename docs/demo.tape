# The README demo, recorded with VHS (https://github.com/charmbracelet/vhs):
#
#   1. Copy examples/hf-text-classification/train.py into an empty folder named sentiment, and cd into it.
#   2. vhs docs/demo.tape          (one real 2x T4 run: about 0.04 GPU hours)
#   3. Cut the time spent in Kaggle's queue and speed up the run (the numbers are from the 0.2.2 recording;
#      read the queue's end and the run's start off your own recording):
#
#      ffmpeg -i demo.mp4 -filter_complex "[0:v]trim=0:14,setpts=PTS-STARTPTS[a];
#        [0:v]trim=1864:2024,setpts=(PTS-STARTPTS)/4[b];[a][b]concat=n=2:v=1:a=0" kgpu-demo.mp4
#
#      The README version also has a card saying how long the queue took and a "4x speed" label.
#   4. GIF: ffmpeg -i kgpu-demo.mp4 -vf "fps=10,scale=1000:-1:flags=lanczos,split[s0][s1];
#        [s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=none:diff_mode=rectangle" demo.gif

Output demo.mp4
Set Shell powershell
Set FontSize 18
Set Width 1400
Set Height 820
Set Padding 24
Set Theme "Catppuccin Mocha"
Set TypingSpeed 60ms
Set Framerate 15

Hide
Type "$env:PYTHONIOENCODING = 'utf-8'; cls"
Enter
Sleep 2s
Show

Sleep 1500ms
Type "kgpu run train.py --exclude 'model/*'"
Sleep 800ms
Enter
Wait+Screen@3600s /state: COMPLETE|kgpu: error|state: ERROR/
Sleep 8s
