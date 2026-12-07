"""Final assembly: loudness-normalised mix, native-1080p masters (with / without burned premium subtitles),
chapter files, thumbnail.

  hq      Final/<name>_HQ.mp4 and Final/<name>_CLEAN_no_subtitles_HQ.mp4  (high bitrate, published as release assets)
  final   Final/<name>.mp4  (two-pass ~1.1 Mb/s copy that fits GitHub's 100 MB file limit)
"""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
NAME = 'BioPixel_Movie_EP01_The_Journey_of_Life'
ASS = R('Subtitles', NAME + '.en.ass')
MASTER = R('Render', 'movie_master.mkv')
VBR = os.environ.get('VBR', '1100k')


def run(cmd, **kw):
    print('>', ' '.join(cmd)[:200], flush=True)
    return subprocess.run(cmd, check=True, **kw)


def chapters_concat():
    lst = R('Render', 'all.txt')
    open(lst, 'w').write(''.join(f"file 'chapter_{c:02d}.mkv'\n" for c in range(1, 11)))
    run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', MASTER])
    os.remove(lst)


def loudnorm():
    src = R('Audio_Mix', 'BioPixel_EP01_premix.wav')
    out = R('Audio_Mix', 'BioPixel_EP01_final_mix.wav')
    p = subprocess.run(['ffmpeg', '-hide_banner', '-i', src, '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json',
                        '-f', 'null', '-'], capture_output=True, text=True)
    m = json.loads(re.search(r'\{[^{}]*"input_i"[^{}]*\}', p.stderr).group(0))
    af = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-af', af + ',aresample=48000', '-c:a', 'pcm_s24le', out])
    return out


META = ['-metadata', 'title=BioPixel Original Movie EP.01 - The Journey of Life',
        '-metadata', 'artist=BioPixel by Boxer', '-metadata', 'language=eng']


def vfilter(subs):
    vf = 'scale=1920:1080:flags=neighbor'
    if subs:
        esc = ASS.replace('\\', '/').replace(':', r'\:').replace("'", r"\'")
        vf += f",ass='{esc}'"
    return vf


def encode_hq(out, subs, audio, crf=16):
    run(['ffmpeg', '-v', 'error', '-y', '-i', MASTER, '-i', audio, '-map', '0:v', '-map', '1:a', '-vf', vfilter(subs),
         '-c:v', 'libx264', '-preset', 'slow', '-tune', 'animation', '-crf', str(crf), '-maxrate', '30M', '-bufsize', '60M',
         '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-level', '4.2', '-r', '30', '-g', '60',
         '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-ac', '2', '-movflags', '+faststart', *META, out])


def encode(out, subs, audio, ss=None, to=None, vbr=VBR, maxrate=4, abr='192k'):
    vf = vfilter(subs)
    seek = []
    if ss is not None:
        seek = ['-ss', f'{ss:.3f}', '-to', f'{to:.3f}']
    common = ['-c:v', 'libx264', '-preset', 'slow', '-tune', 'animation', '-b:v', vbr,
              '-maxrate', f'{maxrate}M', '-bufsize', f'{2 * maxrate}M',
              '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-r', '30', '-g', '60']
    log = R('Render', 'x264pass')
    run(['ffmpeg', '-v', 'error', '-y', *seek, '-i', MASTER, '-vf', vf, *common,
         '-pass', '1', '-passlogfile', log, '-an', '-f', 'mp4', '/dev/null'])
    run(['ffmpeg', '-v', 'error', '-y', *seek, '-i', MASTER, *seek, '-i', audio, '-map', '0:v', '-map', '1:a',
         '-vf', vf, *common, '-pass', '2', '-passlogfile', log, '-c:a', 'aac', '-b:a', abr, '-ar', '48000', '-ac', '2',
         '-movflags', '+faststart', *META, out])
    for f in os.listdir(R('Render')):
        if f.startswith('x264pass'):
            os.remove(R('Render', f))


def main():
    steps = sys.argv[1:] or ['concat', 'hq', 'final', 'chapters', 'thumb']
    os.makedirs(R('Final'), exist_ok=True)
    if 'concat' in steps:
        chapters_concat()
    audio = R('Audio_Mix', 'BioPixel_EP01_final_mix.wav')
    if 'audio' in steps:
        loudnorm()
    if 'send' in steps:  # high quality, but under the 500 MiB in-app delivery limit (~6 Mb/s two-pass)
        encode(R('Final', NAME + '_HQ.mp4'), True, audio, vbr='6000k', maxrate=12, abr='256k')
        encode(R('Final', NAME + '_CLEAN_no_subtitles_HQ.mp4'), False, audio, vbr='6000k', maxrate=12, abr='256k')
    if 'hq' in steps:  # CRF 16 archive master (~870 MB; too large for GitHub or in-app delivery)
        encode_hq(R('Final', NAME + '_HQ.mp4'), True, audio)
        encode_hq(R('Final', NAME + '_CLEAN_no_subtitles_HQ.mp4'), False, audio)
    if 'final' in steps:
        encode(R('Final', NAME + '.mp4'), True, audio)
    if 'clean' in steps:
        encode(R('Final', NAME + '_CLEAN_no_subtitles.mp4'), False, audio)
    if 'chapters' in steps:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import render
        TL, shots, chs = render.load()
        starts = [st for _, _, st in chs] + [TL.duration]
        for c in range(1, 11):
            encode(R(f'Chapter_{c:02d}', f'BioPixel_EP01_Chapter_{c:02d}.mp4'), False, audio,
                   ss=starts[c - 1], to=starts[c], vbr='600k')
    if 'thumb' in steps:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import thumbnail
        thumbnail.main()


if __name__ == '__main__':
    main()
