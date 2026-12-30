def build_centroid_forest(adj):
    """tree/forest를 centroid tree/forest로 변환.

    adj: 노드의 무방향 인접 리스트
    반환: centroid tree의 단방향 (parent, child) 목록
    """
    m = len(adj)
    removed = [False] * m
    centroid_edges = []

    # 분리된 component도 각각 처리
    for seed in range(m):
        if removed[seed]:
            continue

        pending = [(seed, -1)]

        while pending:
            start, parent_centroid = pending.pop()
            if removed[start]:
                continue

            # 현재 component의 DFS 순서와 부모
            parent = {start: -1}
            order = []
            stack = [start]

            while stack:
                v = stack.pop()
                order.append(v)

                for u in adj[v]:
                    if removed[u] or u in parent:
                        continue
                    parent[u] = v
                    stack.append(u)

            # subtree 크기
            sizes = {v: 1 for v in order}

            for v in reversed(order):
                p = parent[v]
                if p != -1:
                    sizes[p] += sizes[v]

            # 제거 시 가장 큰 component가 절반 이하인 centroid
            component_size = len(order)
            centroid = None

            for v in order:
                largest = component_size - sizes[v]

                for u in adj[v]:
                    if parent.get(u) == v:
                        largest = max(largest, sizes[u])

                if largest * 2 <= component_size:
                    centroid = v
                    break

            if centroid is None:
                raise ValueError('연결 구조가 tree/forest인지 확인하세요.')

            if parent_centroid != -1:
                centroid_edges.append((parent_centroid, centroid))

            removed[centroid] = True

            for u in adj[centroid]:
                if not removed[u]:
                    pending.append((u, centroid))

    return centroid_edges
