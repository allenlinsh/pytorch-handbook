import torch

from exercises.ex06_resume_training import restore_checkpoint, save_checkpoint


def new_run(weight=0., lr=0.125, momentum=0.5):
    model = torch.nn.Linear(1, 1, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(weight)
        model.bias.fill_(1.)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    return model, optimizer


def train_one(model, optimizer, pair):
    x, target = pair
    optimizer.zero_grad()
    prediction = model(torch.tensor([[x]], dtype=torch.float64))
    loss = (prediction - target).square().mean()
    loss.backward()
    optimizer.step()
    return loss.item()


def test_restart_before_any_updates(tmp_path):
    path = tmp_path / "start.pt"
    model, optimizer = new_run(weight=3., lr=0.25)
    save_checkpoint(path, model, optimizer, 0)
    restored, resumed = new_run(weight=-7., lr=0.01, momentum=0.)
    assert restore_checkpoint(path, restored, resumed) == 0
    torch.testing.assert_close(restored.weight, model.weight, rtol=0, atol=0)
    assert resumed.param_groups[0]["lr"] == 0.25
    assert resumed.param_groups[0]["momentum"] == 0.5


def test_checkpoint_captures_the_instant_it_was_saved(tmp_path):
    path = tmp_path / "run.pt"
    model, optimizer = new_run()
    train_one(model, optimizer, (2., 5.))
    saved_weight = model.weight.detach().clone()
    saved_buffer = optimizer.state[model.bias]["momentum_buffer"].clone()
    save_checkpoint(path, model, optimizer, 1)
    train_one(model, optimizer, (-1., -3.))
    restored, resumed = new_run(weight=4.)
    assert restore_checkpoint(path, restored, resumed) == 1
    torch.testing.assert_close(restored.weight, saved_weight, rtol=0, atol=0)
    torch.testing.assert_close(
        resumed.state[restored.bias]["momentum_buffer"], saved_buffer, rtol=0, atol=0
    )


def test_remaining_updates_match_uninterrupted_run(tmp_path):
    path = tmp_path / "break.pt"
    batches = [(2., 3.), (-1., -2.), (3., 1.), (0.5, 4.)]
    model, optimizer = new_run()
    for pair in batches[:2]:
        train_one(model, optimizer, pair)
    save_checkpoint(path, model, optimizer, 2)
    expected = [train_one(model, optimizer, pair) for pair in batches[2:]]

    restored, resumed = new_run(weight=9., lr=0.02, momentum=0.)
    index = restore_checkpoint(path, restored, resumed)
    assert index == 2
    actual = [train_one(restored, resumed, pair) for pair in batches[index:]]
    assert actual == expected
    for value, reference in zip(restored.parameters(), model.parameters()):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


def test_end_position_skips_all_completed_batches(tmp_path):
    path = tmp_path / "finished.pt"
    model, optimizer = new_run()
    for target in (1., 2., 3.):
        train_one(model, optimizer, (1., target))
    save_checkpoint(path, model, optimizer, 3)
    restored, resumed = new_run()
    assert restore_checkpoint(path, restored, resumed) == 3
