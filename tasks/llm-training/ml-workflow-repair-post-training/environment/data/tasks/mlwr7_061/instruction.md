Find the last backup before a restart in an interrupted Keras training run. The run used `BackupAndRestore(save_freq=4)` and a fresh callback in each session. The callback ran before the batch logger.

Read `/app/batches.csv`, whose columns are `session,epoch,batch,loss`. Write `/app/out/resume.json` as one JSON object with exactly one field, `backups`: a list containing the last backup position from session 1 as an `[epoch,batch]` pair of integers. For example, the format for a hypothetical backup at epoch 9, batch 3 is `{"backups":[[9,3]]}`.

The callback saves after every four logged batches in a session, beginning with the fourth. For example, if a session begins with epoch 9 batches 0, 1, 2, and 3, the first backup is at epoch 9, batch 3. Epochs and batches start at zero. The callback implementation is provided at `/app/backup_and_restore.py`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
