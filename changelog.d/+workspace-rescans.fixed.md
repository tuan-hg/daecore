Fixed Daecore rescanning the same workspace twice at once since 0.3.0, as after an ignore-file change, and then throwing one rescan's work away. Rescans of one workspace now take turns.
