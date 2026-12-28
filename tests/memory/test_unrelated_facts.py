"""#584, from the real qwen3:8b run for #338: saving "रोहन पुणे में रहता है।" (Rohan lives in Pune) replaced "The dentist
moved to Delhi". Nothing said who the old fact was about, an unclear subject counted as the same as any other, and the
model's UPDATE was trusted. Now two facts need something in common that code can check, or both are kept."""

from __future__ import annotations

import pytest

from sentient.memory.facts import (
    FactMemory,
    common_ground,
    conflict_strength,
    correction_of,
    fact_subjects,
    owned_thing,
    same_subject,
)
from sentient.store.db import Store
from tests.conftest import FakeProvider
from tests.memory.helpers import add_fact

ANALYSIS = {"topics": ["Miscellaneous"], "memory_type": "long-term", "duration": None}
USER = "Maya Rao"
DENTIST = "The dentist moved to Delhi last month."


class SameVectorProvider(FakeProvider):
    """An embedding model that can't tell texts apart, so every saved fact is a close neighbour of the new one."""

    async def embed(self, texts, *, model=None):
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]


@pytest.fixture
async def memory(config, isolated_home):
    store = await Store(isolated_home / "unrelated.db").open()
    config.assistant.user_name = USER
    config.memory.duplicate_similarity = 1.01  # this embedder scores everything 1.0: no near-duplicate skip
    llm = SameVectorProvider()
    yield llm, FactMemory(store, llm, config)
    await store.close()


def _cud(action: str, content: str | None, fact_id: int) -> dict:
    return {"action": action, "fact_id": fact_id, "content": content, "analysis": ANALYSIS}


# (new fact, what the model would store, old fact)
UNRELATED = [
    ("रोहन पुणे में रहता है।", "Rohan lives in Pune.", DENTIST),
    (DENTIST, DENTIST, "रोहन पुणे में रहता है।"),
    ("Rohan lives in Pune.", "Rohan lives in Pune.", DENTIST),
    ("Rohan Pune mein rehta hai.", "Rohan lives in Pune.", DENTIST),
    ("The landlord lives in Pune.", "The landlord lives in Pune.", DENTIST),
    ("The gym moved to Pune.", "The gym moved to Pune.", DENTIST),
    ("She lives in Pune.", "She lives in Pune.", DENTIST),
    ("डेंटिस्ट सोमवार को बंद रहता है।", "The dentist is closed on Monday.", "The office moved to Pune."),
    ("दफ्तर पुणे में है।", "The office is in Pune.", DENTIST),
    ("वह मुंबई में काम करती है।", "She works in Mumbai.", "The gym opens at 6."),
    ("Mera office Pune mein hai.", "Maya's office is in Pune.", DENTIST),
    ("Meri behen Pune mein rehti hai.", "Maya's sister lives in Pune.", "Meri maa Delhi mein rehti hai."),
    ("Rohan ki behen Delhi mein rehti hai.", "Rohan's sister lives in Delhi.", "Rohan Pune mein rehta hai."),
    ("Mera office moved to Pune.", "Maya's office moved to Pune.", "Maya lives in Delhi."),
    ("Meri Behen moved to Pune.", "Maya's sister moved to Pune.", "Maya lives in Delhi."),
    # the same place or the user's name is not enough
    ("the best biryani is in delhi", "The best biryani is in Delhi.", "the dentist appointment is in delhi"),
    ("the dentist appointment is in new delhi", "The dentist is in New Delhi.", "the best biryani is in new delhi"),
    ("रोहन दिल्ली में रहता है।", "Rohan lives in Delhi.", DENTIST),
    ("The landlord told Maya he lives in Delhi.", "The landlord told Maya he lives in Delhi.", "Maya lives in Pune."),
]

# (new fact, what the model stores, old fact)
UPDATES = [
    ("The dentist is now in Mumbai.", "The dentist moved to Mumbai.", DENTIST),
    ("डेंटिस्ट अब मुंबई में है।", "The dentist is in Mumbai.", DENTIST),
    ("The office moved to Pune.", "The office is in Pune.", "The office is in Delhi."),
    ("दफ्तर अब पुणे में है।", "The office is in Pune.", "The office is in Delhi."),
    ("The gym now opens at 7.", "The gym opens at 7.", "The gym opens at 6."),
    ("The favourite cafe is now Blue Tokai.", "The favourite cafe is Blue Tokai.", "The favourite cafe is Third Wave."),
    ("The team meeting is on Tuesday now.", "The team meeting is on Tuesday.", "The team meeting is on Monday."),
    ("Her favourite tea is now black tea.", "Maya's favourite tea is black tea.", "Maya's favourite tea is green tea."),
    ("माया अब दिल्ली में रहती है।", "Maya lives in Delhi.", "Maya lives in Pune."),
    ("रोहन दिल्ली चला गया।", "Rohan moved to Delhi.", "Rohan lives in Pune."),
    ("She now goes to yoga at 7.", "She goes to yoga at 7.", "She goes to yoga at 6."),
    ("Mera naam badal kar Rohan ho gaya hai.", "Mera naam Rohan hai.", "Mera naam Maya hai."),
    ("As of June, apparently Rohan lives in Delhi.", "Rohan lives in Delhi.", "Rohan lives in Pune."),
]


@pytest.mark.parametrize("action", ["UPDATE", "DELETE"])
@pytest.mark.parametrize(("new", "content", "old"), UNRELATED)
async def test_the_model_cannot_replace_or_delete_an_unrelated_fact(memory, new, content, old, action):
    llm, mem = memory
    fid = await add_fact(mem, old)
    llm.json_replies.extend([_cud(action, content if action == "UPDATE" else None, fid)] + [ANALYSIS] * 3)
    out = await mem.remember(new)
    assert out["action"] == "ADD" and out["content"] == new
    assert {f["content"] for f in await mem.list_facts()} == {old, new}
    # the model is not even shown the old fact, so it analyses the new one on its own
    cud = next(c for c in llm.calls if "memory management" in str(c))
    assert old not in cud["messages"][-1]["content"]


@pytest.mark.parametrize(("new", "content", "old"), UPDATES)
async def test_a_real_update_still_replaces(memory, new, content, old):
    llm, mem = memory
    fid = await add_fact(mem, old)
    llm.json_replies.extend([_cud("UPDATE", content, fid)] + [ANALYSIS] * 3)
    out = await mem.remember(new)
    assert out["action"] == "UPDATE" and out["id"] == fid
    assert out["previous"] == old  # what the chat's Undo puts back
    [stored] = await mem.list_facts()
    assert stored["previous_content"] == old  # what the Memory screen shows


async def test_a_rewrite_about_something_else_is_not_stored(memory):
    """The new fact is about the dentist too, but what the model would store is not."""
    llm, mem = memory
    fid = await add_fact(mem, DENTIST)
    llm.json_replies.extend([_cud("UPDATE", "Rohan moved to Mumbai.", fid)] + [ANALYSIS] * 3)
    out = await mem.remember("The dentist is now in Mumbai.")
    assert out["action"] == "ADD" and out["content"] == "The dentist is now in Mumbai."
    assert (await mem.get_fact(fid))["content"] == DENTIST


async def test_a_near_identical_fact_about_something_else_is_not_skipped(memory, config):
    _llm, mem = memory
    config.memory.duplicate_similarity = 0.9
    await add_fact(mem, "The dentist lives in Pune.")
    out = await mem.remember("The landlord lives in Pune.", use_llm=False)
    assert out["action"] == "ADD"
    again = await mem.remember("The landlord lives in Pune now.", use_llm=False)
    assert again["action"] == "SKIP"


@pytest.mark.parametrize(
    ("new", "old", "shared"),
    [
        ("Her sister called.", "The sister moved to Pune.", True),  # the same relation
        ("वह बहन से मिली।", "The sister moved to Pune.", False),  # met her sister: the sister is not the topic
        ("The favourite tea is black tea.", "The favourite colour is blue.", False),  # "favourite" says nothing
        ("The gym opens at 6.", "The shop opens at 6.", False),
        ("It moved to June.", "The trip starts in June.", False),  # only a month
        ("the trip to Goa is in May.", "The office in Goa is closed.", False),  # only a place
        ("राय दिल्ली में है।", "the ray of light is nice.", False),  # sounds alike, but "ray" is not a name
    ],
)
def test_common_ground(new, old, shared):
    assert common_ground(new, old, USER) is shared
    assert common_ground(old, new, USER) is shared


@pytest.mark.parametrize(
    ("text", "subjects"),
    [
        ("Meri behen Pune mein rehti hai.", {"maya rao's sister"}),
        ("Mera dentist Delhi chala gaya.", {"maya rao's dentist"}),
        ("Mera office Pune mein hai.", {"maya rao"}),
        ("Meri Behen moved to Pune.", {"maya rao's sister"}),
        ("Mera naam Maya hai.", {"maya rao"}),
        ("Mera naam badal kar Rohan ho gaya.", {"maya rao"}),
        ("Rohan ki behen Pune mein rehti hai.", {"rohan's sister"}),
        ("Rohan Pune mein rehta hai.", {"rohan"}),
    ],
)
def test_who_a_hinglish_fact_is_about(text, subjects):
    assert fact_subjects(text, USER) == subjects


def test_my_sister_and_my_mother_in_hinglish_are_two_people():
    # "Meri" was read as a name, so code itself replaced one with the other, without the model
    sister, mother = "Meri behen Pune mein rehti hai.", "Meri maa Delhi mein rehti hai."
    assert not same_subject(sister, mother, USER)
    assert correction_of(sister, mother, USER) is None
    assert correction_of("Meri behen ab Delhi mein rehti hai.", sister, USER)


@pytest.mark.parametrize("user", ["", "May"])
async def test_the_users_own_job_is_still_corrected_whatever_the_user_is_called(memory, config, user):
    # CodeRabbit on #590: "user" (no name set) and "may" are also words that say nothing
    config.assistant.user_name = user
    _llm, mem = memory
    fid = await add_fact(mem, "I work at Acme.")
    out = await mem.remember("I now work at Globex.", use_llm=False)
    assert out["action"] == "UPDATE" and out["id"] == fid


def test_my_office_in_hinglish_is_corrected_by_my_office_only():
    old = "Mera office Delhi mein hai."
    assert correction_of("Mera office ab Pune mein hai.", old, USER)
    assert correction_of("Meri gym ab Pune mein hai.", old, USER) is None


# ------------------------------------------------------------------ a possessive is about the thing owned, not its owner
HOME = "Maya lives in Delhi."
NOT_THE_OWNER = [
    ("Maya's office moved to Pune.", HOME),
    ("Maya Rao's office moved to Pune.", HOME),
    ("My office moved to Pune.", HOME),
    ("The user's office moved to Pune.", HOME),
    ("Maya's Office moved to Pune.", HOME),
    ("Maya's new office moved to Pune.", HOME),
    ("Maya's bank moved to Pune.", "I live in Delhi."),
    ("My sister's flat is in Pune.", HOME),
    ("My sister's flat moved to Pune.", "Maya's sister lives in Delhi."),
    ("Maya's sister Priya's flat moved to Pune.", "Priya lives in Delhi."),
    ("Rohan's gym moved to Pune.", "Rohan lives in Delhi."),
    ("Maya's gym moved to Pune.", "Maya's office moved to Delhi."),
    ("Maya's favourite colour is Teal.", "Maya's favourite tea is Assam."),
    ("Mera office moved to Pune.", HOME),
    ("Mera Office Pune mein hai.", HOME),
    ("Meri Behen moved to Pune.", HOME),
    ("Meri behen ka flat Pune mein hai.", "Meri behen Delhi mein rehti hai."),
    ("Rohan ka office Pune mein hai.", "Rohan Delhi mein rehta hai."),
    ("मेरा दफ्तर पुणे चला गया।", HOME),
    ("माया का दफ्तर पुणे में है।", "माया दिल्ली में रहती है।"),
    ("माया राव का दफ्तर पुणे में है।", HOME),
    ("मेरी बहन का फ्लैट पुणे में है।", "मेरी बहन दिल्ली में रहती है।"),
    ("रोहन का जिम पुणे में है।", "Rohan lives in Delhi."),
]
THE_SAME_THING = [
    ("Maya's office moved to Delhi.", "Maya's office is in Pune."),
    ("My office moved to Delhi.", "Maya's office is in Pune."),
    ("Maya's new office is in Delhi.", "Maya's office is in Pune."),
    ("My sister's flat is in Delhi now.", "Maya's sister's flat is in Pune."),
    ("The office moved to Delhi.", "Maya's office is in Pune."),
    ("Mera office ab Delhi mein hai.", "Mera office Pune mein hai."),
    ("Mera Office moved to Delhi.", "Maya's office moved to Pune."),
    ("Meri Behen moved to Delhi.", "Maya's sister lives in Pune."),
    ("मेरा दफ्तर दिल्ली चला गया।", "Maya's office is in Pune."),
    ("माया का दफ्तर अब दिल्ली में है।", "माया का दफ्तर पुणे में है।"),
    # what a possessive names can still be about the person
    ("Maya's home is in Delhi now.", "Maya lives in Pune."),
    ("Maya's job is at Google.", "Maya works at Infosys."),
    ("Mira's school now starts in July.", "Maya's daughter Mira starts school in June."),
    ("Maya's favourite tea is black tea.", "Maya prefers green tea."),
    ("Mera ghar ab Delhi mein hai.", "Maya lives in Pune."),
]


@pytest.mark.parametrize(("new", "old"), NOT_THE_OWNER)
async def test_a_thing_someone_owns_never_replaces_its_owner(memory, new, old):
    assert correction_of(new, old, USER) is None and correction_of(old, new, USER) is None
    assert conflict_strength(new, old, USER) == 0  # nor does the nightly tidying pair them
    llm, mem = memory
    fid = await add_fact(mem, old)
    llm.json_replies.extend([_cud("UPDATE", new, fid)] + [ANALYSIS] * 3)
    out = await mem.remember(new)
    assert out["action"] == "ADD"
    assert {f["content"] for f in await mem.list_facts()} == {old, out["content"]}


@pytest.mark.parametrize(("new", "old"), THE_SAME_THING)
def test_a_new_fact_about_the_same_thing_may_replace_it(new, old):
    assert same_subject(new, old, USER) and common_ground(new, old, USER)


@pytest.mark.parametrize("new", ["Maya's office moved to Delhi.", "My office is in Delhi now."])
async def test_the_office_moving_replaces_where_the_office_was(memory, new):
    _llm, mem = memory
    fid, home = await add_fact(mem, "Maya's office is in Pune."), await add_fact(mem, "Maya lives in Mumbai.")
    out = await mem.remember(new, use_llm=False)
    assert out["action"] == "UPDATE" and out["id"] == fid
    assert (await mem.get_fact(home))["content"] == "Maya lives in Mumbai."


async def test_a_home_near_the_office_is_not_replaced_by_the_office(memory):
    # the old fact mentions the office, so the model may see it, but code never decides it is the same
    _llm, mem = memory
    home = "Maya lives near her office in Delhi."
    fid = await add_fact(mem, home)
    out = await mem.remember("Maya's office moved to Pune.", use_llm=False)
    assert out["action"] == "ADD" and (await mem.get_fact(fid))["content"] == home


@pytest.mark.parametrize(
    ("text", "thing"),
    [
        ("Maya's office moved to Pune.", "office"),
        ("Mera naya daftar Pune mein hai.", "office"),
        ("Mera Office moved to Pune.", "office"),
        ("मेरा नया दफ्तर पुणे में है।", "office"),
        ("My sister's flat is in Pune.", "flat"),
        ("Maya's Delhi flat is big.", "flat"),
        ("Maya's job interview is on Monday.", "interview"),
        ("Maya's sister lives in Pune.", None),
        ("Maya's moving to Delhi.", None),
        ("Maya's home is in Pune.", None),
        ("Mera naam Maya hai.", None),
        ("मेरा नाम माया है।", None),
        ("रोहन के पास एक कार है।", None),
        ("Rohan ke liye ek gift lena hai.", None),
    ],
)
def test_what_a_possessive_is_about(text, thing):
    found = owned_thing(text, USER)
    assert thing in found if thing else not found
