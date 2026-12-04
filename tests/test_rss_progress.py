from liquid_collection.rss_progress import EpisodeProgress,duration
import io
import os


def test_progress_partial_completion_reassignment_and_exposure():
    now=[0.];p=EpisodeProgress('test',3,2,10,.02,clock=lambda:now[0])
    for _ in range(5):p.advance([True,True],[])
    now[0]=10
    assert '33.3%' in p.line() and 'episodes=0/3' in p.line()
    assert 'cohort_ETA~00:00:20' in p.line()
    p.advance([True,True],[0])
    assert p.ages==[0,6] and p.completed==1
    # Slot zero gets its next episode; slot one terminates.
    p.advance([True,True],[1])
    assert p.ages==[1,0] and p.completed==2
    p.advance([True,False],[0])
    assert '100.0%' in p.line() and 'episodes=3/3' in p.line()
    assert abs(p.exposure-.30)<1e-12


def test_progress_cadence_and_forced_final(capsys):
    now=[0.];p=EpisodeProgress('test',1,1,10,.02,interval=10,clock=lambda:now[0])
    p.emit();assert not capsys.readouterr().out
    p.emit(force=True);assert 'cohort_ETA~--:--:--' in capsys.readouterr().out
    now[0]=9;p.advance([True],[]);p.emit();assert not capsys.readouterr().out
    now[0]=10;p.emit();assert '10.0%' in capsys.readouterr().out
    p.advance([True],[0]);p.emit(force=True)
    assert '100.0%' in capsys.readouterr().out
    assert duration(3661)=='01:01:01'


def test_terminal_updates_in_place_without_wrapping(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):return True
    stream=Terminal()
    monkeypatch.setattr('liquid_collection.rss_progress.shutil.get_terminal_size',lambda:os.terminal_size((80,24)))
    p=EpisodeProgress('a long payload label',1,1,10,.02,stream=stream)
    p.emit(force=True);p.advance([True],[]);p.emit(force=True)
    text=stream.getvalue()
    assert '\n' not in text and text.count('\r\033[2K')==2
    assert all(len(line)<=79 for line in text.split('\r\033[2K'))
    p.advance([True],[0]);p.emit(force=True)
    assert stream.getvalue().count('\n')==1


def test_redirected_output_is_plain_lines():
    stream=io.StringIO();p=EpisodeProgress('test',1,1,10,.02,stream=stream)
    p.emit(force=True);p.emit(force=True)
    assert stream.getvalue().count('\n')==2
    assert '\r' not in stream.getvalue() and '\033' not in stream.getvalue()
