-- name: ListFines :many
SELECT id, patron_id, amount_cents, currency FROM fines WHERE patron_id = ? ORDER BY id;

-- name: AddFine :one
INSERT INTO fines (patron_id, amount_cents, currency) VALUES (?, ?, ?) RETURNING *;
