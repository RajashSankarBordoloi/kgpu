# The README demo, recorded with VHS (https://github.com/charmbracelet/vhs). It shows a real run (2x T4, 2026-12-24,
# 93.3% test accuracy, 0.05 GPU hours) whose saved log was played back through kgpu at 8 times the speed, without the
# wait in Kaggle's queue. The label says so. Recorded with kgpu 0.11.0.
#
#   Record a run anew:   kgpu init cifar10, cd cifar10, vhs demo.tape
#   Label and convert:   ffmpeg -i demo.mp4 -vf "trim=1.2:48,setpts=PTS-STARTPTS,drawtext=x=w-tw-28:y=h-th-24:
#                          fontsize=26:fontcolor=0xa6adc8:text='8x speed, without the wait for a machine':
#                          enable='between(t,7.4,30.8)',fps=8,scale=1000:-1:flags=lanczos,split[s0][s1];[s0]
#                          palettegen=max_colors=160[p];[s1][p]paletteuse=dither=none:diff_mode=rectangle" demo.gif

Output demo.mp4
Set Shell powershell
Set FontSize 18
Set Width 1200
Set Height 760
Set Padding 24
Set Theme "Catppuccin Mocha"
Set TypingSpeed 60ms
Set Framerate 10

Hide
Type "$env:PYTHONIOENCODING = 'utf-8'; function prompt {'> '}; cls"
Enter
Sleep 2s
Show

Sleep 1500ms
Type "kgpu run train.py --time 8m"
Sleep 800ms
Enter
Wait+Screen@5400s /Run 1 (finished|failed|reached|was|got|ended)/
Sleep 7s
Type "kgpu runs"
Sleep 500ms
Enter
Sleep 9s
