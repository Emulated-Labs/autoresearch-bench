cherimoya.cherimoya
===================

.. module:: cherimoya.cherimoya

The top-level module exposes the model and the EMA helper used during
training. The Cheri Block is in :doc:`cheri`.


Cherimoya
---------

.. autoclass:: Cherimoya
   :members: forward, fit, save, load
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__


EMA
---

.. autoclass:: EMA
   :members: update, apply_shadow, restore
   :undoc-members:

   .. rubric:: Constructor

   .. automethod:: __init__

Used internally by :meth:`Cherimoya.fit`: a shadow copy of every
floating-point parameter (decay 0.999 by default) is updated after
every optimizer step, swapped in for validation
(``apply_shadow``/``restore``), and applied to the saved checkpoints
at the end of each improvement and at the very end of training.

The shadow weights are kept on the same device as the model. They
are not part of the ``state_dict`` and are not saved with
``Cherimoya.save``. They exist only for the duration of the training
run.
