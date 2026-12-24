/**
 * @file t2_talkover.h
 * @brief Notices someone talking over T2's own voice, without T2 setting itself off.
 *
 * T2's mics hear its own speaker, and the echo canceller leaves some of that behind. The codec also
 * records exactly what the speaker is given, so for every frame we know how loud T2 is and how loud the
 * cleaned mic is. The gap between the two (the "leak") is learned while T2 talks. Someone talking makes
 * the mic louder than the leak explains. Then:
 *   1. T2 turns itself down 18 dB at once, which takes its own voice out of the mic;
 *   2. if the mic is still as loud, that's a person: stop. If not, it was echo: turn back up and expect
 *      a bigger leak next time.
 * No ESP-IDF in here, so it can be tested on a computer (core/tests/test_talkover.py).
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

typedef enum {
    T2_TALK_NONE = 0,
    T2_TALK_DIP,        /* Someone may be talking: turn T2 down and listen */
    T2_TALK_RESUME,     /* It was T2's own echo: back to normal volume */
    T2_TALK_STOP,       /* Someone is talking */
} t2_talk_action_t;

#define T2_TALK_REF_FRAMES  10

/* What was heard during one reply, to tell why someone talking over it didn't stop it */
typedef struct {
    float ref_db;               /* T2 at its loudest */
    float room_db;              /* how noisy the room was before it */
    int loud_ms;                /* mic loud enough to be a person */
    int voice_ms;               /* ...and the voice detector agreed */
    int over_ms;                /* ...and louder than T2's own echo explains */
    int dip_talk_ms;            /* talking heard in the last turn-down that didn't become a stop */
} t2_talk_heard_t;

typedef struct {
    float leak_db;              /* cleaned mic minus speaker reference: learned, near its loudest */
    float loud_db;              /* how loud T2 has been playing lately */
    float learned_at_db;        /* the loudest T2 was while learning: much louder leaks differently */
    bool  learned;
    int   stale_ms;             /* loud playback since the echo last came near leak_db */
    int   learn_ms;             /* playback heard so far while learning the first estimate */
    float ref[T2_TALK_REF_FRAMES];  /* recent speaker levels: the mic hears them a little later */
    int   ref_pos;
    int   play_ms;              /* since this reply started, up to ONSET_MS */
    float room_db;              /* the room's noise at its louder moments, from when nobody is using T2 */
    float suspect_db;           /* how loud the mic was just before turning down */
    int   over_ms;              /* how much of the last moments was louder than the leak */
    bool  dipped;
    bool  dip_loud;             /* ...from a volume where T2's echo is as loud as a person */
    int   dip_ms;               /* time since turning down */
    int   talk_ms;              /* talking heard since then */
    int   false_alarms;         /* lately */
    int   rest_ms;              /* don't try again for this long after a false alarm */
    int64_t suspect_since_ms;
    uint32_t dips, stops;
    t2_talk_heard_t heard;
} t2_talkover_t;

void t2_talkover_init(t2_talkover_t *t);
/** A reply is starting or has ended: forget the moment, keep the learned leak. */
void t2_talkover_reset(t2_talkover_t *t);
/** One mic frame while T2 is idle: learns how noisy the room is. */
void t2_talkover_room(t2_talkover_t *t, float mic_db, int frame_ms);
/** One mic frame while T2 is talking. Levels in dBFS; can_stop is false when only a dip is wanted. */
t2_talk_action_t t2_talkover_step(t2_talkover_t *t, float mic_db, float ref_db, bool vad_speech,
                                  int frame_ms, bool can_stop, int64_t now_ms);
