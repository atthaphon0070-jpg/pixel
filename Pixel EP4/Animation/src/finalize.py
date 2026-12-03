"""Mux final deliverables + stills + automated QC report."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PROJ = os.path.abspath(os.path.join(HERE, '..', '..'))
R = os.path.join(PROJ, 'Render')
F = os.path.join(PROJ, 'Final')
MIX = os.path.join(PROJ, 'Sound_Effects', 'Pixel_EP04_mix.wav')
NAME = 'Pixel_EP04_Why_Does_Hitting_Your_Funny_Bone_Hurt'

def run(*a):
    return subprocess.run(list(a), check=True, capture_output=True, text=True)

def mux(video, out):
    run('ffmpeg', '-v', 'error', '-y', '-i', video, '-i', MIX, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
        '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart', '-shortest', out)

def still(video, t, out):
    run('ffmpeg', '-v', 'error', '-y', '-ss', str(t), '-i', video, '-frames:v', '1', out)

if __name__ == '__main__':
    os.makedirs(F, exist_ok=True)
    final = os.path.join(F, NAME + '.mp4')
    clean = os.path.join(F, NAME + '_Clean_No_Subtitles.mp4')
    mux(os.path.join(R, 'video_sub.mp4'), final)
    mux(os.path.join(R, 'video_clean.mp4'), clean)
    run('cp', os.path.join(PROJ, 'Subtitles', 'Pixel_EP04_English.srt'), os.path.join(F, NAME + '_English.srt'))
    still(clean, 3.85, os.path.join(F, NAME + '_Cover.png'))
    still(final, 0, os.path.join(F, NAME + '_Opening_Frame.png'))
    still(final, 70.95, os.path.join(F, NAME + '_Closing_Frame.png'))
    # QC
    rep = {}
    pr = json.loads(run('ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', final).stdout)
    v = [s for s in pr['streams'] if s['codec_type'] == 'video'][0]
    a = [s for s in pr['streams'] if s['codec_type'] == 'audio'][0]
    rep['duration_s'] = float(pr['format']['duration'])
    rep['video'] = '%s %sx%s %s' % (v['codec_name'], v['width'], v['height'], v['r_frame_rate'])
    rep['frames'] = int(v.get('nb_frames', 0))
    rep['audio'] = '%s %s Hz %s ch' % (a['codec_name'], a['sample_rate'], a['channels'])
    bd = subprocess.run(['ffmpeg', '-hide_banner', '-i', final, '-vf', 'blackdetect=d=0.05:pix_th=0.06', '-an', '-f', 'null', '-'],
                        capture_output=True, text=True).stderr
    rep['black_segments'] = [l.strip() for l in bd.splitlines() if 'black_start' in l]
    fd = subprocess.run(['ffmpeg', '-hide_banner', '-i', final, '-vf', 'freezedetect=n=0.0005:d=0.5', '-an', '-f', 'null', '-'],
                        capture_output=True, text=True).stderr
    rep['frozen_segments'] = [l.strip() for l in fd.splitlines() if 'freeze_start' in l]
    lo = subprocess.run(['ffmpeg', '-hide_banner', '-i', final, '-af', 'ebur128=peak=true', '-vn', '-f', 'null', '-'],
                        capture_output=True, text=True).stderr
    summ = lo[lo.rfind('Summary'):]
    rep['loudness'] = ' | '.join(l.strip() for l in summ.splitlines() if l.strip().startswith(('I:', 'Peak:', 'LRA:')))
    json.dump(rep, open(os.path.join(F, 'QC_report.json'), 'w'), indent=2)
    print(json.dumps(rep, indent=2))
