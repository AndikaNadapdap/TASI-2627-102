import math


def _mean(values):
	return (sum(values) / len(values)) if values else 0.0


def _extract_wisata_ids(recommendations, top_k):
	wisata_ids = []
	for rec in recommendations[:top_k]:
		# Support both tuple format (wisata, rest, hotel) and plain wisata-id string.
		if isinstance(rec, (list, tuple)) and rec:
			wisata_ids.append(str(rec[0]))
		else:
			wisata_ids.append(str(rec))
	return wisata_ids


def recall_at_k(recs, gt):
	return len(set(recs) & gt) / len(gt) if gt else 0.0


def hit_at_k(recs, gt):
	return 1.0 if any(r in gt for r in recs) else 0.0


def mrr_at_k(recs, gt):
	for i, r in enumerate(recs):
		if r in gt:
			return 1.0 / (i + 1)
	return 0.0


def ndcg_at_k(recs, gt):
	dcg = 0.0
	for i, r in enumerate(recs):
		if r in gt:
			dcg += 1.0 / math.log2(i + 2)

	ideal_hits = min(len(gt), len(recs))
	idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

	return dcg / idcg if idcg > 0 else 0.0


def evaluate_recommendations(results, evaluation_user_ids, ground_truth, top_k):
	recalls, hits, mrrs, ndcgs = [], [], [], []
	skipped = 0

	for uid in evaluation_user_ids:
		if uid not in results or uid not in ground_truth:
			skipped += 1
			continue

		recs = _extract_wisata_ids(results[uid], top_k)
		gt = ground_truth[uid]

		recalls.append(recall_at_k(recs, gt))
		hits.append(hit_at_k(recs, gt))
		mrrs.append(mrr_at_k(recs, gt))
		ndcgs.append(ndcg_at_k(recs, gt))

	return {
		"evaluated_users": len(recalls),
		"skipped_users": skipped,
		"recall": _mean(recalls),
		"hit": _mean(hits),
		"mrr": _mean(mrrs),
		"ndcg": _mean(ndcgs),
	}
