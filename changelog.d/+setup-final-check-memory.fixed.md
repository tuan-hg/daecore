Fixed `daecore setup` ending with exit code 1 when other programs briefly left too little memory for its final test of the models. It now waits up to three minutes and checks again.
