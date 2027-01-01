"""The lease of the frames ends by itself: a page that left does not keep them coming."""


def test_frames_stop_when_the_lease_is_not_renewed(make_printer):
    printer = make_printer().start()
    client = printer.client()
    seconds = client.call('server.shaketune.watch')['seconds']
    run = client.call('server.shaketune.start', test={'frames': 100_000, 'interval': 0.1})['run']

    client.listen(seconds / 2)
    in_the_lease = len(client.notified)
    assert in_the_lease > 20
    # Renewed: the frames come for longer than one lease
    client.call('server.shaketune.watch')
    client.listen(seconds / 2 + 3)
    assert len(client.notified) > in_the_lease + 20
    client.listen(seconds / 2 + 2)
    after_the_lease = len(client.notified)
    client.listen(3)

    assert len(client.notified) == after_the_lease
    assert client.call('server.shaketune.propose')['running']['run'] == run
    client.call('server.shaketune.stop')
    assert client.events(run)[-1] == {'event': 'end', 'exit_code': 1}
