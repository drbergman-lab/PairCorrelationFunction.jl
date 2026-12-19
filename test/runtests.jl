using PairCorrelationFunction
using Test, Plots

@generated function ≂(x, y)
    if !isempty(fieldnames(x)) && x == y
        mapreduce(n -> :(isequal(x.$n, y.$n)), (a,b)->:($a && $b), fieldnames(x))
    else
        :(x == y)
    end
end

@testset "PairCorrelationFunction.jl" begin
    # 2D testing
    xlims = (-450.0, 450.0)
    ylims = (-450.0, 450.0)
    radii = 0:20.0:1280.0
    constants = Constants(xlims, ylims, radii)

    centers_matrix = [
        20.0 30.0;
        -200.0 100.0;
        300.0 -400.0;
        0.0 0.0;
    ]

    targets_matrix = [
        10.0 20.0;
        -150.0 50.0;
        250.0 -350.0;
        5.0 5.0;
        100.0 200.0;
        -300.0 400.0;
        400.0 -400.0
    ]

    g = pcf(centers_matrix, targets_matrix, constants)
    @test all(g.g .>= 0.0 .|| isnan.(g.g))

    Base.show(stdout, MIME"text/plain"(), g)

    g_self = pcf(centers_matrix, constants)
    @test all(g_self.g .>= 0.0 .|| isnan.(g_self.g))

    dr = 20.0
    constants_v2 = Constants(xlims, ylims, dr)
    @test constants ≂ constants_v2
    g_v2 = pcf(centers_matrix, targets_matrix, constants_v2)
    @test g ≂ g_v2
    @test all(g_v2.g .>= 0.0 .|| isnan.(g_v2.g))

    pcfplot(g)
    pcfplot(g.g)
    pcfplot(constants.radii, g_self)
    pcfplot([g, g_self])
    pcfplot(constants.radii[1:end-1], [g, g_self])
    
    G = hcat(g, g_self)
    Base.show(stdout, MIME"text/plain"(), G)
    pcfplot(G)
    pcfplot(G.g)
    pcfplot([G, G], clims=(0.0, 2.0))
    pcfplot([G.g, G.g])
    pcfplot([100.0, 200.0], G)
    pcfplot([100.0, 200.0], constants.radii, G)
    @test_throws ArgumentError pcfplot("not_correct_input")

    #3D testing
    zlims = (-450.0, 450.0)
    radii = 0:20.0:1560.0
    constants_3d = Constants(xlims, ylims, zlims, radii)
    centers_matrix_3d = [
        20.0 30.0 40.0;
        -200.0 100.0 -50.0;
        300.0 -400.0 200.0;
        0.0 0.0 0.0;
    ]
    targets_matrix_3d = [
        10.0 20.0 30.0;
        -150.0 50.0 -25.0;
        250.0 -350.0 100.0;
        5.0 5.0 5.0;
        100.0 200.0 -100.0;
        -300.0 400.0 150.0;
        400.0 -400.0 -200.0
    ]

    g3 = pcf(centers_matrix_3d, targets_matrix_3d, constants_3d)
    @test all(g3.g .>= 0.0 .|| isnan.(g3.g))

    constants_3d_v2 = Constants(xlims, ylims, zlims, dr)
    @test constants_3d ≂ constants_3d_v2
    @test g3 ≂ pcf(centers_matrix_3d, targets_matrix_3d, constants_3d_v2)
    
    #! test that the error is thrown when the centers are outside the limits
    centers_matrix_3d = [
        -500.0 500.0 500.0
    ]

    @test_throws AssertionError pcf(centers_matrix_3d, targets_matrix_3d, constants_3d)

    #! do PCF that we can compute by hand to verify
    xlims = (0.0, 1.0)
    ylims = (0.0, 1.0)
    radii = 0:5.0:10.0
    constants = Constants(xlims, ylims, radii)
    centers_matrix = [
        0.5 0.5
    ]
    targets_matrix = [
        0.25 0.25
    ]
    g = pcf(centers_matrix, targets_matrix, constants)
    @test all(g.g .>= 0.0 .|| isnan.(g.g))
    @test g.g[1] == 1.0
    @test all(isnan.(g.g[2:end]) .|| g.g[2:end] .== 0.0)

    Base.show(stdout, MIME"text/plain"(), constants)

    #! test when g is constant
    G_uniform = deepcopy(G)
    G_uniform.g .= 1.0
    pcfplot(G_uniform)

end

@testset "Shell volumes" begin
    computeVolume = PairCorrelationFunction.computeVolume

    #! 2D: the annuli out to the domain diagonal tile the whole domain, wherever the center is
    constants_2d = Constants((0.0, 900.0), (-100.0, 500.0), 20.0) #! radii extend past the domain diagonal
    for relative_center in ([450.0, 300.0], [1.0, 1.0], [899.0, 2.0], [10.0, 590.0], [0.0, 300.0])
        A = computeVolume(relative_center, constants_2d)
        @test length(A) == length(constants_2d.radii) - 1
        @test all(A .>= -1e-8 * constants_2d.domain_volume)
        @test sum(A) ≈ constants_2d.domain_volume rtol = 1e-8
    end

    #! 3D: the shells out to the domain diagonal tile the whole domain, wherever the center is
    constants_3d = Constants((0.0, 900.0), (-100.0, 500.0), (-450.0, 450.0), 20.0) #! radii extend past the domain diagonal
    for relative_center in ([450.0, 300.0, 450.0], [1.0, 1.0, 1.0], [899.0, 2.0, 3.0], [10.0, 590.0, 880.0], [0.0, 300.0, 450.0], [100.0, 500.0, 450.0])
        V = computeVolume(relative_center, constants_3d)
        @test length(V) == length(constants_3d.radii) - 1
        @test all(V .>= -1e-8 * constants_3d.domain_volume)
        @test sum(V) ≈ constants_3d.domain_volume rtol = 1e-8
    end

    #! 3D, ball fully inside the domain: each shell is 4/3 π (r₂³ - r₁³)
    cube = (-450.0, 450.0)
    constants_cube = Constants(cube, cube, cube, 0.0:20.0:440.0)
    r = collect(constants_cube.radii)
    V = computeVolume([450.0, 450.0, 450.0], constants_cube)
    @test V ≈ (4π / 3) .* diff(r .^ 3)

    #! 3D, ball crossing walls: subtract the caps beyond each wall (valid while the caps do not overlap)
    cap(r, h) = r <= h ? 0.0 : π * (r - h)^2 * (2r + h) / 3 #! volume of the part of a ball of radius r beyond a plane at distance h from its center

    #! one wall at distance 100 (the other walls are at least 450 away)
    cumulative = [(4π / 3) * ri^3 - cap(ri, 100.0) for ri in r]
    @test computeVolume([100.0, 450.0, 450.0], constants_cube) ≈ diff(cumulative)

    #! two walls at distances 100 and 150; caps do not overlap while r <= sqrt(100² + 150²) ≈ 180.3
    constants_two_walls = Constants(cube, cube, cube, 0.0:10.0:180.0)
    r = collect(constants_two_walls.radii)
    cumulative = [(4π / 3) * ri^3 - cap(ri, 100.0) - cap(ri, 150.0) for ri in r]
    @test computeVolume([100.0, 150.0, 450.0], constants_two_walls) ≈ diff(cumulative)
end

@testset "Uniform random points give g ≈ 1" begin
    #! no fixed seed: with many points and an average over many annuli, these loose checks hold for any draw
    n = 1500
    average(v) = sum(v) / length(v)
    away_from_zero(constants) = 0.1 .< (constants.radii[1:end-1] .+ constants.radii[2:end]) ./ 2 .< 0.8

    #! 2D
    constants = Constants((0.0, 1.0), (0.0, 2.0), 0.05)
    sel = away_from_zero(constants)
    points = [rand(n) (2 .* rand(n))]
    g_self = pcf(points, constants)
    @test abs(average(g_self.g[sel]) - 1) < 0.1
    @test all(0.75 .< g_self.g[sel] .< 1.25)
    g_cross = pcf(points, [rand(n) (2 .* rand(n))], constants)
    @test abs(average(g_cross.g[sel]) - 1) < 0.1
    @test all(0.75 .< g_cross.g[sel] .< 1.25)

    #! 3D
    constants = Constants((0.0, 1.0), (0.0, 2.0), (0.0, 1.5), 0.05)
    sel = away_from_zero(constants)
    points = [rand(n) (2 .* rand(n)) (1.5 .* rand(n))]
    g_self = pcf(points, constants)
    @test abs(average(g_self.g[sel]) - 1) < 0.1
    @test all(0.75 .< g_self.g[sel] .< 1.25)
    g_cross = pcf(points, [rand(n) (2 .* rand(n)) (1.5 .* rand(n))], constants)
    @test abs(average(g_cross.g[sel]) - 1) < 0.1
    @test all(0.75 .< g_cross.g[sel] .< 1.25)
end
