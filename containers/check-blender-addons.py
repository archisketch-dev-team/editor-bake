"""Configure the isolated Blender preferences used by dev scene bakes."""

import os
from pathlib import Path

import addon_utils
import bpy


def main(engine_path='/opt/uvpackmaster4'):
    assert bpy.app.version[:3] == (5, 3, 0), bpy.app.version_string
    config = Path(os.environ['BLENDER_USER_CONFIG']).resolve()
    if not config.is_dir() or Path(bpy.utils.user_resource('CONFIG')).resolve() != config:
        raise RuntimeError('Blender is not using the designated bake configuration directory')
    simplebake = addon_utils.enable('SimpleBake', default_set=True, persistent=True)
    assert simplebake is not None and simplebake.bl_info['version'] == (2, 9, 11)
    bpy.context.preferences.addons['SimpleBake'].preferences.no_update_check = True
    from SimpleBake.bake_operators.common_bake_support import common_prestart

    assert callable(common_prestart) and hasattr(bpy.context.scene, 'SimpleBake_Props')
    assert addon_utils.enable('uvpackmaster4', default_set=True, persistent=True) is not None

    from uvpackmaster4.register_utils import get_engine_version, register_engine

    register_engine(engine_path)
    version, _, devices = get_engine_version()
    assert tuple(version) == (4, 1, 4), version
    assert devices, 'UVPackmaster did not find a CPU device'
    assert bpy.ops.wm.save_userpref() == {'FINISHED'}


if __name__ == '__main__':
    main()
