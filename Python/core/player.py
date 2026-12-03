from typing import List
from .card import Card

class Player:
    """
    幻卡玩家类，包含手牌（剩余卡牌）、已用卡牌。
    """
    def __init__(self, name: str, hand: List[Card]):
        self.name = name  # 玩家名称
        self.hand = hand  # 剩余手牌（List[Card]）
        self.used_cards: List[Card] = []  # 已用卡牌

    def play_card(self, card: Card):
        """打出一张卡牌，移出手牌，加入已用卡牌。"""
        if card in self.hand:
            self.hand.remove(card)
            self.used_cards.append(card)

    def get_playable_cards(self, rules: List[str] = None) -> List[Card]:
        """
        获取当前可以使用的卡牌列表：
        - 秩序：若仍有 can_use=True 的牌则返回它们（根节点队首）；打出后按稳定实例序号推进到下一张顺位手牌。
        - 混乱：若仍有 can_use=True 的牌则返回它们（根节点强制牌）；否则回退全部剩余手牌（搜索器在非根节点使用 Expectiminimax）。
        - 其余规则：全部手牌都可用。
        """
        if not self.hand:
            return []
        is_order = bool(rules and '秩序' in rules)
        is_chaos = bool(rules and '混乱' in rules)
        if is_order or is_chaos:
            usable = [card for card in self.hand if card.can_use]
            if usable:
                return usable
            if is_order:
                next_card = min(
                    self.hand,
                    key=lambda c: c._order_idx if getattr(c, '_order_idx', -1) >= 0 else 10**9,
                )
                return [next_card]
            return list(self.hand)
        return list(self.hand)  # 正常情况下所有手牌都可用

    def __repr__(self):
        return f"Player({self.name}, hand={self.hand}, used={self.used_cards})" 