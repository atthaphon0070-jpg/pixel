"""Mux final deliverables + cover image."""
import os, subprocess, shutil
import scenes, compose

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R, F = os.path.join(ROOT, 'Render'), os.path.join(ROOT, 'Final')
mix = os.path.join(ROOT, 'Audio_Mix', 'EP10_final_mix.wav')


def mux(video, out, master=None):
    # high-quality master (CRF 14) kept locally under Render/; delivery = CRF 20, tune animation (<100 MB)
    if master:
        subprocess.check_call(['ffmpeg', '-v', 'error', '-y', '-i', video, '-i', mix, '-map', '0:v', '-map', '1:a',
                               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-shortest',
                               '-movflags', '+faststart', master])
    subprocess.check_call(['ffmpeg', '-v', 'error', '-y', '-i', video, '-i', mix, '-map', '0:v', '-map', '1:a',
                           '-c:v', 'libx264', '-preset', 'slow', '-tune', 'animation', '-crf', '20',
                           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-shortest',
                           '-movflags', '+faststart', out])


mux(os.path.join(R, 'video_subs.mp4'), os.path.join(F, 'Pixel_EP10_The_Birth_Of_Three_Swimmers.mp4'),
    os.path.join(R, 'MASTER_Pixel_EP10_The_Birth_Of_Three_Swimmers_crf14.mp4'))
mux(os.path.join(R, 'video_clean.mp4'), os.path.join(F, 'Pixel_EP10_The_Birth_Of_Three_Swimmers_CLEAN_no_subtitles.mp4'))
compose.write_srt(os.path.join(ROOT, 'Subtitles', 'Pixel_EP10_The_Birth_Of_Three_Swimmers.en.srt'))
shutil.copy(os.path.join(ROOT, 'Subtitles', 'Pixel_EP10_The_Birth_Of_Three_Swimmers.en.srt'),
            os.path.join(F, 'Pixel_EP10_The_Birth_Of_Three_Swimmers.en.srt'))
t = 72.9
pix, ov = scenes.render_frame(t)
compose.compose(pix, ov, t, subs=False).save(os.path.join(F, 'Pixel_EP10_cover.png'))
print('done')
