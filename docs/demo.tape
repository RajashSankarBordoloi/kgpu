# The README demo, recorded with VHS (https://github.com/charmbracelet/vhs):
#
#   1. kgpu init cifar10, cd cifar10
#   2. vhs demo.tape              (one real 2x T4 run: about 0.06 GPU hours)
#   3. Speed up the wait and the run, and say so on the picture. The times are from the 0.7.0 recording: the machine
#      was there after 1062 s, the run and its download were over at 1274 s, and the recording at 1289 s.
#
#      T="drawtext=x=w-tw-28:y=h-th-24:fontsize=26:fontcolor=0xa6adc8"
#      ffmpeg -i demo.mp4 -filter_complex "[0:v]trim=2.2:15,setpts=PTS-STARTPTS[a];
#        [0:v]trim=15:1062,setpts=(PTS-STARTPTS)/260,$T:text='17 minutes of waiting in 4 seconds'[b];
#        [0:v]trim=1062:1274,setpts=(PTS-STARTPTS)/8,$T:text='8x speed'[c];
#        [0:v]trim=1274:1289,setpts=PTS-STARTPTS[d];[a][b][c][d]concat=n=4:v=1:a=0,fps=10" cut.mp4
#   4. ffmpeg -i cut.mp4 -vf "fps=8,scale=1000:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=160
#        [p];[s1][p]paletteuse=dither=none:diff_mode=rectangle" demo.gif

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
Type "kgpu run train.py --time 10m"
Sleep 800ms
Enter
Wait+Screen@5400s /Run 1 (finished|failed|reached|was|got|ended)/
Sleep 7s
Type "kgpu runs"
Sleep 500ms
Enter
Sleep 9s
