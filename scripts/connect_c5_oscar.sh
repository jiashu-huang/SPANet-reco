#!/usr/bin/env bash
# Run interactively on BRUX. Password and Duo stay in the user's terminal.
set -euo pipefail
umask 077
c5_socket_dir=/isilon/export/home/jhuan166/Vcb/.oscar-c5-ssh
mkdir -p "$c5_socket_dir"
if [[ ! -O "$c5_socket_dir" || -L "$c5_socket_dir" ]]; then
  echo 'The C5 connection directory must be owned by this user and not be a symlink.' >&2
  exit 1
fi
chmod 700 "$c5_socket_dir"
c5_socket="$c5_socket_dir/control"
if ssh -F /dev/null -S "$c5_socket" -O check jhuan166@ssh.ccv.brown.edu 2>/dev/null; then
  echo 'The private C5 Oscar connection is already available.'
  exit 0
fi
ssh -F /dev/null -M -N -f -S "$c5_socket" \
  -o ControlPersist=4h -o ServerAliveInterval=60 -o ServerAliveCountMax=3 \
  -o StrictHostKeyChecking=yes jhuan166@ssh.ccv.brown.edu
echo 'C5 Oscar connection ready. It expires after four idle hours.'
