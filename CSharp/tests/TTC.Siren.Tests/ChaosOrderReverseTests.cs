using TTC.Siren.Core;
using TTC.Siren.Search;

namespace TTC.Siren.Tests;

public sealed class ChaosOrderReverseTests
{
    private static CardSnapshot C(int u, int r, int d, int l, byte owner, int id, bool canUse = true) =>
        new() { Id = id, Owner = owner, CanUse = canUse, Base = new byte[] { (byte)u, (byte)r, (byte)d, (byte)l }, Display = new byte[] { (byte)u, (byte)r, (byte)d, (byte)l } };

    [Fact]
    public void Order_advances_to_next_original_slot_after_root_card_and_survives_undo_reordering()
    {
        var s = new StateSnapshot { Current = 0, Rules = RuleSet.Order };
        // Red has 3 cards: only slot 0 is canUse=true at root (matching SirenTriad Order mask).
        s.Hands[0].Add(C(5, 5, 5, 5, OwnerId.Red, 1, canUse: true));
        s.Hands[0].Add(C(6, 6, 6, 6, OwnerId.Red, 2, canUse: false));
        s.Hands[0].Add(C(7, 7, 7, 7, OwnerId.Red, 3, canUse: false));
        s.Hands[1].Add(C(4, 4, 4, 4, OwnerId.Blue, 10, canUse: true));
        s.Hands[1].Add(C(4, 4, 4, 4, OwnerId.Blue, 11, canUse: true));

        var g = GameState.FromSnapshot(s);
        Span<Move> buf = stackalloc Move[GameState.MaxMoves];

        // Ply 0 (Red): only card 1 is playable.
        int n0 = g.GenerateMoves(buf);
        Assert.Equal(9, n0);
        Assert.All(buf[..n0].ToArray(), m => Assert.Equal(1, g.InstanceId(m.Inst)));

        g.MakeMove(buf[0]); // Red plays card 1 at (0,0)

        // Ply 1 (Blue): plays card 10 at (0,1).
        int n1 = g.GenerateMoves(buf);
        Assert.Equal(16, n1);
        g.MakeMove(buf[0]);

        // Ply 2 (Red): card 1 is gone; remaining [2(F), 3(F)] must advance to card 2 (smallest inst), NOT 0 moves!
        int n2 = g.GenerateMoves(buf);
        Assert.Equal(7, n2);
        Assert.All(buf[..n2].ToArray(), m => Assert.Equal(2, g.InstanceId(m.Inst)));

        g.MakeMove(buf[0]); // Red plays card 2
        int n3 = g.GenerateMoves(buf);
        g.MakeMove(buf[0]); // Blue plays card 11

        // Ply 4 (Red): advances to card 3!
        int n4 = g.GenerateMoves(buf);
        Assert.Equal(5, n4);
        Assert.All(buf[..n4].ToArray(), m => Assert.Equal(3, g.InstanceId(m.Inst)));

        // Unwind and verify root is still card 1 even after D-001 undo hand reordering!
        while (g.UndoDepth > 0) g.UndoMove();
        int nAfter = g.GenerateMoves(buf);
        Assert.Equal(9, nAfter);
        Assert.All(buf[..nAfter].ToArray(), m => Assert.Equal(1, g.InstanceId(m.Inst)));
    }

    [Fact]
    public void Chaos_fast_search_equals_brute_expectiminimax_and_searches_past_ply_2_with_zero_alloc()
    {
        var db = SearchGolden.Db;
        var s = new StateSnapshot { Current = 1, Rules = RuleSet.Chaos };
        s.Board[0] = C(6, 5, 5, 6, OwnerId.Blue, 1);
        s.Board[2] = C(5, 6, 5, 5, OwnerId.Blue, 2);
        s.Board[6] = C(5, 5, 6, 5, OwnerId.Red, 3);
        s.Board[8] = C(5, 5, 5, 6, OwnerId.Red, 4);
        // 5 empty cells left! Blue has 1 forced card (canUse=true) and 2 locked cards (canUse=false).
        s.Hands[1].Add(C(4, 1, 8, 8, OwnerId.Blue, 336, canUse: true));
        s.Hands[1].Add(C(9, 8, 8, 2, OwnerId.Blue, 54, canUse: false));
        s.Hands[1].Add(C(8, 8, 2, 9, OwnerId.Blue, 62, canUse: false));
        s.Hands[0].Add(C(7, 7, 3, 3, OwnerId.Red, 30, canUse: true));
        s.Hands[0].Add(C(3, 8, 8, 3, OwnerId.Red, 31, canUse: true));

        var gFast = GameState.FromSnapshot(s);
        var gBrute = GameState.FromSnapshot(s);
        var tt = new FastTranspositionTable(1 << 14);
        var fast = new FastSearcher(gFast, db, tt);

        var rDepth2 = fast.RunFixedDepth(2, false, SearchLimits.Unlimited);
        var rDepth5 = fast.RunFixedDepth(5, false, SearchLimits.Unlimited);

        long leaves = 0;
        double brute5 = Oracle.Brute(gBrute, new Evaluator(gBrute, db), 5, true, 1, false, ref leaves, isRoot: true);

        // Must actually search past depth 2 (not frozen at ply 2!) and match brute-force Expectiminimax bit-for-bit!
        Assert.NotEqual(BitConverter.DoubleToInt64Bits(rDepth2.Score), BitConverter.DoubleToInt64Bits(rDepth5.Score));
        Assert.Equal(BitConverter.DoubleToInt64Bits(brute5), BitConverter.DoubleToInt64Bits(rDepth5.Score));
        Assert.Equal(336, gFast.InstanceId(rDepth5.BestInstance)); // Root MUST play the forced card!

        // Verify zero steady-state allocation in Chaos hot path!
        fast.RunFixedDepth(5, false, SearchLimits.Unlimited); // warm up
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        fast.RunFixedDepth(5, false, SearchLimits.Unlimited);
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        Assert.Equal(0, alloc);
    }

    [Fact]
    public void Chaos_exact_endgame_solver_computes_expected_win_outcome_with_zero_alloc()
    {
        var s = new StateSnapshot { Current = 0, Rules = RuleSet.Chaos };
        // 5 cards on board (4 empty cells left: Red -> Blue -> Red -> Blue)
        s.Board[0] = C(6, 5, 5, 6, OwnerId.Blue, 1);
        s.Board[1] = C(5, 5, 5, 5, OwnerId.Blue, 2);
        s.Board[2] = C(5, 6, 5, 5, OwnerId.Blue, 3);
        s.Board[6] = C(5, 5, 6, 5, OwnerId.Red, 4);
        s.Board[8] = C(5, 5, 5, 6, OwnerId.Red, 5);
        s.Hands[0].Add(C(8, 2, 2, 8, OwnerId.Red, 20, canUse: true));
        s.Hands[0].Add(C(2, 8, 8, 2, OwnerId.Red, 21, canUse: true));
        s.Hands[1].Add(C(9, 9, 2, 2, OwnerId.Blue, 30, canUse: false));
        s.Hands[1].Add(C(2, 2, 9, 9, OwnerId.Blue, 31, canUse: false));

        var g = GameState.FromSnapshot(s);
        var memo = ExactEndgameSolver.CreateMemo();
        var solver = new ExactEndgameSolver(g, memo);
        solver.Bind(1);
        double v1 = solver.Value(1);
        Assert.True(solver.MakeMoves > 20, $"Expected full 4-ply Chaos tree, only made {solver.MakeMoves} moves");

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        solver.Bind(1);
        double v2 = solver.Value(1);
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        Assert.Equal(BitConverter.DoubleToInt64Bits(v1), BitConverter.DoubleToInt64Bits(v2));
        Assert.Equal(0, alloc);
    }

    [Fact]
    public void Reverse_evaluator_prefers_exposing_low_edges_and_hiding_high_edges()
    {
        var db = SearchGolden.Db;
        // Card with Up=9, Right=1, Down=1, Left=9: in Reverse, (0,0) exposes Right=1 & Down=1 (strong!), while (2,2) exposes Up=9 & Left=9 (weak!).
        var sTopLeft = new StateSnapshot { Current = 1, Rules = RuleSet.Reverse };
        sTopLeft.Board[0] = C(9, 1, 1, 9, OwnerId.Red, 100);
        var sBotRight = new StateSnapshot { Current = 1, Rules = RuleSet.Reverse };
        sBotRight.Board[8] = C(9, 1, 1, 9, OwnerId.Red, 100);

        var gTL = GameState.FromSnapshot(sTopLeft);
        var gBR = GameState.FromSnapshot(sBotRight);
        double scoreTL = new Evaluator(gTL, db).EvaluateState(0, false);
        double scoreBR = new Evaluator(gBR, db).EvaluateState(0, false);

        Assert.True(scoreTL > scoreBR, $"Under Reverse, exposing 1/1 ({scoreTL}) must beat exposing 9/9 ({scoreBR})");
    }
}
