"""The Runs tab: find run trajectories and play them.

* :mod:`.model` -- which atoms are shown (component, layer, element); numpy only;
* :mod:`.viewer` -- the player: an ovito viewport on a private scene, a frame bar
  and the filter tree;
* :mod:`.pane` -- the tab: a folder of runs, their trajectories, and the viewer.

Nothing is imported here, so ``import frictionsim2d.gui.trajectory`` loads neither
Qt nor ovito.
"""
