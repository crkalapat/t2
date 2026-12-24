/**
 * @file t2_talkover.c
 * @brief See t2_talkover.h.
 */
#include "t2_talkover.h"

#include <string.h>

#define QUIET_DB        -96.0f
#define MIN_TALK_DB     -62.0f  /* Quieter than this isn't someone talking to T2; Core listens for softer voices */
#define MIN_DIPPED_DB   -68.0f  /* ...while turned down, when its softer syllables can be heard too */
#define OVER_LEAK_DB    4.0f    /* This much louder than the leak explains */
#define LOUD_RANGE_DB   10.0f   /* Learn the leak only while T2 is about as loud as it gets */
#define LOUD_FALL_DB_S  3.0f
#define FIRST_LEARN_MS  700     /* Playback to hear before trusting the leak after power-on */
#define STALE_MS        800     /* T2 loud this long without that much leak: the canceller got better, so relearn */
#define STALE_DB        4.0f
#define STALE_FALL_DB_S 8.0f
#define SUSPECT_MS      130     /* This much of it: turn down and listen */
#define SUSPECT_MAX_MS  260
/* Above about 65% volume the speaker distorts and what leaks is as loud as a person, and jumps around: only
 * someone clearly louder is worth turning down for. */
#define LOUD_ECHO_DB    -46.0f
#define LOUD_OVER_DB    6.0f
#define ECHO_DROP_DB    10.0f   /* Turning down 18 dB takes echo down this much at least; a person stays as loud */
#define ROOM_START_DB   -75.0f
#define ROOM_MARGIN_DB  5.0f    /* In a noisy room, only someone louder than its noise stops T2 */
#define ROOM_UP_DB_S    2.0f
#define ONSET_MS        700     /* A reply's first sound gets past the canceller; nobody interrupts it this early */
#define VOLUME_UP_DB    6.0f    /* The volume went up: the speaker leaks differently now, so learn it again */
#define SETTLE_MS       70      /* The turned-down echo is still arriving */
#define LOUD_SETTLE_MS  190     /* ...for longer from high volume: T2 cut itself off on the tail of its own word */
#define CONFIRM_MS      130     /* Talking heard while turned down: it's a person */
#define GIVE_UP_MS      650
#define NOBODY_MS       320     /* Not a sound since turning down: it was echo. A shorter hole in what T2 is saying */
#define REST_MS         1200    /* Doubles with every false alarm: dipping again and again sounds choppy */
#define MAX_REST_SHIFT  4
#define FALSE_ALARM_DB  3.0f

void t2_talkover_init(t2_talkover_t *t)
{
    memset(t, 0, sizeof(*t));
    t->leak_db = t->loud_db = t->learned_at_db = QUIET_DB;
    t->room_db = ROOM_START_DB;
    for (int i = 0; i < T2_TALK_REF_FRAMES; i++) t->ref[i] = QUIET_DB;
}

void t2_talkover_reset(t2_talkover_t *t)
{
    t->over_ms = t->dip_ms = t->talk_ms = t->play_ms = 0;
    if (t->false_alarms > 0) t->false_alarms--;
    t->dipped = false;
    t->heard = (t2_talk_heard_t){ .ref_db = QUIET_DB };
    for (int i = 0; i < T2_TALK_REF_FRAMES; i++) t->ref[i] = QUIET_DB;
}

void t2_talkover_room(t2_talkover_t *t, float mic_db, int frame_ms)
{
    /* Settles where 1 frame in 10 is louder */
    float step = ROOM_UP_DB_S * (float)frame_ms / 1000.0f;
    t->room_db += mic_db > t->room_db ? step : -step / 9.0f;
    if (t->room_db < ROOM_START_DB) t->room_db = ROOM_START_DB;
}

/* The leak only shows while T2 is loud. In the gaps between its words the mic hears the room, and next to a
 * nearly silent speaker any sound there looks like a huge leak: a normal voice then passed for echo. */
static void learn(t2_talkover_t *t, float leak, bool louder, int frame_ms)
{
    if (!t->learned) {
        if (leak > t->leak_db || louder) t->leak_db = leak;
        t->learn_ms += frame_ms;
        t->learned = t->learn_ms >= FIRST_LEARN_MS;
        return;
    }
    /* Settles where 1 frame in 20 is louder */
    float step = (float)frame_ms / 100.0f;
    t->leak_db += leak > t->leak_db ? step : -step / 19.0f;
    /* After a restart the canceller needs about 6 s of playback to learn the room, and its echo falls by
     * 25 dB: follow it down quickly instead of expecting the old one for a minute */
    t->stale_ms = leak > t->leak_db - STALE_DB ? 0 : t->stale_ms + frame_ms;
    if (t->stale_ms > STALE_MS) t->leak_db -= STALE_FALL_DB_S * (float)frame_ms / 1000.0f;
}

t2_talk_action_t t2_talkover_step(t2_talkover_t *t, float mic_db, float ref_db, bool vad_speech,
                                  int frame_ms, bool can_stop, int64_t now_ms)
{
    t->ref[t->ref_pos] = ref_db;
    t->ref_pos = (t->ref_pos + 1) % T2_TALK_REF_FRAMES;
    float ref = QUIET_DB;
    for (int i = 0; i < T2_TALK_REF_FRAMES; i++) {
        if (t->ref[i] > ref) ref = t->ref[i];
    }

    const bool louder = ref > t->loud_db + 3.0f;
    if (t->learned && ref > t->learned_at_db + VOLUME_UP_DB) {
        t->learned = false;
        t->learn_ms = t->over_ms = 0;
    }
    if (!t->learned && ref > t->learned_at_db) t->learned_at_db = ref;
    t->loud_db -= LOUD_FALL_DB_S * (float)frame_ms / 1000.0f;
    if (ref > t->loud_db) t->loud_db = ref;

    const bool was_learned = t->learned;
    float expected = ref + t->leak_db;
    /* (In a noisy room the noise gets learned as leak too: that isn't T2 being loud) */
    const bool loud_echo = t->loud_db + t->leak_db > LOUD_ECHO_DB && t->loud_db + t->leak_db > t->room_db + 10.0f;
    if (t->play_ms < ONSET_MS) t->play_ms += frame_ms;
    bool over = was_learned && t->play_ms >= ONSET_MS && vad_speech && mic_db > (t->dipped ? MIN_DIPPED_DB : MIN_TALK_DB)
                && mic_db > t->room_db + ROOM_MARGIN_DB && (!t->dipped || mic_db > t->suspect_db - ECHO_DROP_DB)
                && mic_db > expected + (loud_echo ? LOUD_OVER_DB : OVER_LEAK_DB);

    if (ref_db > t->heard.ref_db) t->heard.ref_db = ref_db;
    if (mic_db > MIN_TALK_DB) {
        t->heard.loud_ms += frame_ms;
        if (vad_speech) t->heard.voice_ms += frame_ms;
    }
    if (over) t->heard.over_ms += frame_ms;

    if (t->dipped) {
        t->dip_ms += frame_ms;
        const int settle_ms = t->dip_loud ? LOUD_SETTLE_MS : SETTLE_MS;
        if (t->dip_ms > settle_ms && over) t->talk_ms += frame_ms;
        if (t->talk_ms >= CONFIRM_MS && can_stop) {
            t->stops++;
            t->false_alarms = t->rest_ms = 0;
            t2_talkover_reset(t);
            return T2_TALK_STOP;
        }
        if (t->dip_ms >= GIVE_UP_MS || (t->dip_loud && t->dip_ms >= NOBODY_MS && t->talk_ms == 0)) {
            /* Someone is talking but may not stop T2: stay down while they do */
            if (!can_stop && t->talk_ms >= CONFIRM_MS) {
                t->dip_ms = settle_ms;
                t->talk_ms = 0;
                return T2_TALK_NONE;
            }
            t->dipped = false;
            t->over_ms = 0;
            t->rest_ms = REST_MS << t->false_alarms;
            if (t->false_alarms < MAX_REST_SHIFT) t->false_alarms++;
            t->leak_db += FALSE_ALARM_DB;
            t->heard.dip_talk_ms = t->talk_ms;
            return T2_TALK_RESUME;
        }
        return T2_TALK_NONE;
    }

    if (t->rest_ms > 0) t->rest_ms -= frame_ms;
    if (over) {
        if (t->over_ms == 0) {
            t->suspect_since_ms = now_ms;
            t->suspect_db = mic_db;
        }
        t->suspect_db += 0.3f * (mic_db - t->suspect_db);
        t->over_ms += frame_ms;
        if (t->over_ms > SUSPECT_MAX_MS) t->over_ms = SUSPECT_MAX_MS;
        if (t->over_ms >= SUSPECT_MS && t->rest_ms <= 0) {
            t->dipped = true;
            t->dip_loud = loud_echo;
            t->dip_ms = t->talk_ms = 0;
            t->dips++;
            return T2_TALK_DIP;
        }
    } else {
        /* Words have gaps: lose the count at half the speed it builds */
        t->over_ms -= (frame_ms + 1) / 2;
        if (t->over_ms < 0) t->over_ms = 0;
        if (ref > -60.0f && ref > t->loud_db - LOUD_RANGE_DB) learn(t, mic_db - ref, louder, frame_ms);
    }
    return T2_TALK_NONE;
}
