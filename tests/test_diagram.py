from simpletour import MODES, choice_tree


def test_choice_tree_draws_the_nests_modes_and_scales(region):
    tree = choice_tree(region, "work")
    assert tree.splitlines()[0] == "flowchart TD"
    labels = ("car nest<br/>scale 0.8", "transit nest<br/>scale 0.7", "active nest<br/>scale 0.8", "time scale 0.5")
    assert all(label in tree for label in labels)
    assert all(f'["{mode}"]' in tree for mode in MODES)
    assert "candidate lots<br/>lot scale 0.4" in tree and "drop-off points a leg<br/>lot scale 0.4" in tree
