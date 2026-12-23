Fixed `daecore update` and other commands that pause Daecore giving up when it was only slow to answer. They now wait a few seconds longer, as `daecore restart` already does.
