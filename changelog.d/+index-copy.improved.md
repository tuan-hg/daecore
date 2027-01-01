Improved how long `daecore refresh` and other commands that copy the search index take. They rewrite far less on the disk, and read a finished copy in full only once to check it.
