import gc
import weakref
from io import BytesIO

import pytest

from xmltodict import parse


def test_ordered_content_disabled_by_default():
    xml = '<p>Hello <b>world</b>!</p>'
    assert parse(xml) == {'p': {'b': 'world', '#text': 'Hello !'}}


def test_ordered_content_mixed_text_and_elements():
    xml = '<p>Hello <b>world</b>!</p>'
    result = parse(xml, ordered_content=True)
    b = {'#text': 'world', '#content': ['world']}
    assert result == {
        'p': {
            '#text': 'Hello !',
            'b': b,
            '#content': ['Hello', {'b': b}, '!'],
        }
    }


def test_ordered_content_interleaved_repeated_children():
    xml = '<a><b>1</b><c>2</c><b>3</b></a>'
    result = parse(xml, ordered_content=True)
    content = result['a']['#content']
    assert [next(iter(node)) for node in content] == ['b', 'c', 'b']
    # the regular dict view still works as usual
    assert result['a']['b'] == [
        {'#text': '1', '#content': ['1']},
        {'#text': '3', '#content': ['3']},
    ]


def test_ordered_content_empty_and_text_only_elements():
    assert parse('<a/>', ordered_content=True) == {'a': None}
    assert parse('<a>hi</a>', ordered_content=True) == {
        'a': {'#text': 'hi', '#content': ['hi']}}


def test_ordered_content_with_attributes():
    result = parse('<a x="1">t<b y="2">u</b></a>', ordered_content=True)
    b = {'@y': '2', '#text': 'u', '#content': ['u']}
    assert result == {
        'a': {'@x': '1', '#text': 't', 'b': b, '#content': ['t', {'b': b}]}}


def test_ordered_content_custom_content_key():
    result = parse('<a>x<b/></a>', ordered_content=True, content_key='#order')
    assert result['a']['#order'] == ['x', {'b': None}]


def test_ordered_content_comments():
    xml = '<a>x<!--note-->y<b/></a>'
    result = parse(xml, ordered_content=True, process_comments=True)
    assert result['a']['#content'] == [
        'x', {'#comment': 'note'}, 'y', {'b': None}]


def test_ordered_content_comments_ignored_by_default():
    xml = '<a>x<!--note-->y</a>'
    result = parse(xml, ordered_content=True)
    assert result['a']['#content'] == ['xy']


def test_ordered_content_strip_whitespace():
    xml = '<a>\n  <b/>\n  <c/>\n</a>'
    result = parse(xml, ordered_content=True)
    assert result['a']['#content'] == [{'b': None}, {'c': None}]
    result = parse(xml, ordered_content=True, strip_whitespace=False)
    assert result['a']['#content'] == [
        '\n  ', {'b': None}, '\n  ', {'c': None}, '\n']


def test_ordered_content_character_callbacks_coalesced():
    # A multi-byte character split across chunks reaches the handler through
    # several character-data callbacks; it must become a single text node.
    chunks = [b'<a>caf\xc3', b'\xa9</a>']
    assert parse(iter(chunks), ordered_content=True) == {
        'a': {'#text': 'café', '#content': ['café']}}


@pytest.mark.parametrize('input_mode', ['string', 'bytes', 'file', 'generator-1',
                                        'generator-3', 'generator-7'])
def test_ordered_content_independent_of_input_chunks(input_mode):
    xml = '<a>head<b>inner <c/> tail</b>mid<d/>tail</a>'
    if input_mode == 'string':
        xml_input = xml
    elif input_mode == 'bytes':
        xml_input = xml.encode('utf-8')
    elif input_mode == 'file':
        xml_input = BytesIO(xml.encode('utf-8'))
    else:
        size = int(input_mode.rsplit('-', 1)[1])
        data = xml.encode('utf-8')
        xml_input = (data[i:i + size] for i in range(0, len(data), size))
    expected = parse(xml, ordered_content=True)
    assert parse(xml_input, ordered_content=True) == expected


def _stream(xml_input, depth, **kwargs):
    items = []
    parse(xml_input, item_depth=depth,
          item_callback=lambda path, item: items.append(item) or True,
          **kwargs)
    return items


def test_ordered_content_streaming():
    xml = '<r><item>one <b>x</b></item><item>two</item></r>'
    b = {'#text': 'x', '#content': ['x']}
    assert _stream(xml, 2, ordered_content=True) == [
        {'#text': 'one', 'b': b, '#content': ['one', {'b': b}]},
        {'#text': 'two', '#content': ['two']},
    ]


def test_ordered_content_streaming_matches_nonstreaming():
    xml = '<r><item>a<b>bb</b>c</item><item>d</item></r>'
    streamed = _stream(xml, 2, ordered_content=True)
    assert streamed == parse(xml, ordered_content=True)['r']['item']


def test_ordered_content_streaming_independent_of_input_chunks():
    xml = '<r><item>a<b>bb</b>c</item><item>d <e/> f</item></r>'
    expected = _stream(xml, 2, ordered_content=True)
    data = xml.encode('utf-8')
    for size in (1, 3, 7):
        chunks = (data[i:i + size] for i in range(0, len(data), size))
        assert _stream(chunks, 2, ordered_content=True) == expected


def test_ordered_content_streaming_releases_emitted_items():
    # Items delivered to item_callback must not be kept alive by the
    # handler's state (e.g. by a parent ordered-content list).
    xml = '<r>%s</r>' % ''.join(
        '<item>n%d<b>x</b>tail</item>' % i for i in range(50))
    refs = []

    def cb(path, item):
        refs.append(weakref.ref(item))
        return True

    parse(xml, item_depth=2, ordered_content=True, item_callback=cb,
          dict_constructor=_TrackableDict)
    gc.collect()
    assert [ref() for ref in refs] == [None] * len(refs)


class _TrackableDict(dict):
    # Plain dicts do not support weak references; this subclass does.
    pass
