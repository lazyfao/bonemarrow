# SPDX-License-Identifier: Apache-2.0
"""Bake ASCII coverage only. No text layout, UI drawing or font engine in the host at boot."""
import ctypes as C
import hashlib
from pathlib import Path
import shutil

# Debian fonts-liberation 1:2.1.5-3. Pin each face before rasterizing it.
FACES = {
    'Sans-Regular': 'bade59d822652f76e6941aa87b40a87c13d1cc70db98ededb5011127efafd1d3',
    'Sans-Bold': '1b5f2da6f4cadce4c05b9ecebe3a6fcd374eb95ae443605e799f4c3287978939',
    'Mono-Regular': '5883330d94debd992952cd8f0571b225f478c2d797d3f36c7521b0a5c9bde0f2',
}


def bake_intro(root, out):
    # Fixed 1024x768 console: the supplied compact variant fits at 10x16.
    folder = root/'assets/intro'
    text = (folder/'frames.txt').read_bytes()
    rgb = (folder/'colors.rgb').read_bytes()
    rows = text.split(b'\n')
    if (len(rows) != 2401 or rows[-1] or any(len(x) != 66 for x in rows[:-1])
            or len(rgb) != 3+3*66*24*100 or any(not 32 <= n <= 126 for n in b''.join(rows))):
        raise ValueError('invalid BoneMarrow ASCII sequence')
    with (out/'intro_data.h').open('w') as f:
        for name, data in [('bm_ascii', b''.join(rows)), ('bm_rgb', rgb)]:
            f.write('static const unsigned char '+name+'[]={\n')
            for i in range(0, len(data), 66):
                f.write(','.join(map(str, data[i:i+66]))+',\n')
            f.write('};\n')


def bake(out):
    root = Path(__file__).resolve().parents[1]
    bake_intro(root, out)
    shutil.copyfile(root/'vendor/console-font/OFL.txt', out/'OFL.txt')
    # Cairo's FT backend rasterizes a named file without font substitution.
    ft, ca = C.CDLL('libfreetype.so.6'), C.CDLL('libcairo.so.2')
    for name in ('image_surface_create_for_data', 'create', 'ft_font_face_create_for_ft_face'):
        getattr(ca, 'cairo_'+name).restype = C.c_void_p
    lib = C.c_void_p()
    if ft.FT_Init_FreeType(C.byref(lib)):
        raise ValueError('FreeType initialization')
    buf = C.create_string_buffer(40*40)
    surface = C.c_void_p(ca.cairo_image_surface_create_for_data(buf, 2, 40, 40, 40))
    ctx = C.c_void_p(ca.cairo_create(surface))
    ca.cairo_set_source_rgb(ctx, *map(C.c_double, [1, 1, 1]))
    with (out/'glyphs.h').open('w') as f:
        f.write('/* SPDX-License-Identifier: OFL-1.1 | see OFL.txt */\n')
        for name, style, size in [('brand','Sans-Bold',23), ('title','Sans-Bold',34),
                                  ('small','Sans-Regular',14), ('label','Sans-Bold',15),
                                  ('mono','Mono-Regular',16)]:
            path = Path('/usr/share/fonts/truetype/liberation')/f'Liberation{style}.ttf'
            if hashlib.sha256(path.read_bytes()).hexdigest() != FACES[style]:
                raise ValueError('unexpected font '+str(path))
            face = C.c_void_p()
            if ft.FT_New_Face(lib, bytes(path), 0, C.byref(face)):
                raise ValueError(path)
            font = C.c_void_p(ca.cairo_ft_font_face_create_for_ft_face(face, 0))
            ca.cairo_set_font_face(ctx, font)
            ca.cairo_set_font_size(ctx, C.c_double(size))
            f.write('static const Glyph '+name+'[95]={\n')
            for i in range(32, 127):
                s = bytes([i])
                ext = (C.c_double*6)()
                ca.cairo_text_extents(ctx, s, ext)
                ca.cairo_surface_flush(surface)
                C.memset(buf, 0, len(buf))
                ca.cairo_surface_mark_dirty(surface)
                ca.cairo_move_to(ctx, C.c_double(2), C.c_double(30))
                ca.cairo_show_text(ctx, s)
                ca.cairo_surface_flush(surface)
                if ca.cairo_status(ctx) or not 0 < ext[4] < 38:
                    raise ValueError('glyph rasterization failed')
                f.write('{%d,{' % round(ext[4])+','.join(map(str,buf.raw))+'}},\n')
            f.write('};\n')
            ca.cairo_font_face_destroy(font)
    ca.cairo_destroy(ctx)
    ca.cairo_surface_destroy(surface)
    # The short-lived builder retains FT faces while Cairo caches scaled fonts.
    return hashlib.sha256((out/'glyphs.h').read_bytes()).hexdigest()


if __name__ == '__main__':
    import sys
    print(bake(Path(sys.argv[1])))
