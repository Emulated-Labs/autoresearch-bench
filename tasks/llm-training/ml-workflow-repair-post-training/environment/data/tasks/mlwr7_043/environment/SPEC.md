# Reading the records

Each `JOB_submitted.pkl` is a Python pickle containing a submitit delayed submission. The job ID is the `JOB` part of its filename, and the `kwargs` dictionary gives its configuration. For example, `pickle.load(open(path, 'rb')).kwargs` might be `{'lr': 0.7, 'max_depth': 4}`.

The corresponding `JOB_0_result.pkl`, if present, is a pickle of `(status, value)`. For example, `('success', {'val_acc': 0.875})` means the job succeeded; `('error', 'Traceback ...')` means it did not. A job with no result file is not successful.

For example, if successful jobs `12`, `34`, and `56` have `(lr, max_depth)` values `(0.7, 4)`, `(0.2, 6)`, and `(0.7, 2)`, their order is `["34", "56", "12"]`.
