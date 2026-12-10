/* Custom vocabulary as phrase boosting. While decoding, every token that starts a listed phrase or continues one
 * matched so far gets the phrase's boost added to its logit. A token that wins only because of its boost starts a
 * speculation: the decoder saves its state and goes on. Once a phrase is complete the speculation is kept; when the
 * matches run out first, or the transcript ends, the decoder restores the saved state and takes the token the model
 * wanted. So the vocabulary changes the text only by whole phrases. */
#ifndef FSTT_BOOST_H
#define FSTT_BOOST_H
#include "stt.h"

#define BOOST_ACTIVE 32 /* partial matches followed at once */

/* Phrases matched so far: phrase index and bytes matched. */
typedef struct { int p, o; } boost_match;
typedef struct {
    int n;
    boost_match a[BOOST_ACTIVE];
} boost_state;

/* Rebuild the match tables after the vocabulary changed. Returns -1 when out of memory. */
int boost_prepare(fstt *m);
static inline int boost_on(const fstt *m) { return m->boost && m->boost_n; }
/* The next token after state s: plain, the argmax of logits, unless a boosted token scores higher. */
int boost_pick(fstt *m, const boost_state *s, const float *logits, int plain);
/* Advance s past token tok. Returns 1 if tok completes a phrase. */
int boost_next(const fstt *m, boost_state *s, int tok);
void boost_free(fstt *m);

#endif
